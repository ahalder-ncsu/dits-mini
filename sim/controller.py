"""Flight computer (100 Hz). Reads only aircraft config and gains JSON (no plant internals).

Pipeline inside Controller.step():
  position_loop   (x, y, vx, vy) -> (roll_cmd, pitch_cmd)   [outer PD, tilt-limited]
  altitude_loop   z              -> u_z                     [inner LQ]
  attitude_loops  roll, pitch, yaw -> (u_p, u_q, u_r)       [inner LQ, yaw wrapped]
  a_hat           first-order actuator lag estimate         [anti-windup / lead feedback]
  yaw filter      optional low-pass to cancel spin-up lead
  mixer           (thrust, Mx, My, Mz, v_batt) -> throttles [thrust -> roll/pitch -> yaw]

cmd = [x, y, z, vx, vy, yaw]  (NED [m, m/s, rad])
"""
from types import SimpleNamespace
import json
import numpy as np

KEYS = ("K_ROLL", "K_PITCH", "K_YAW", "K_ALT", "TAU_ACT", "KP_POS", "KD_POS",
        "PILOT_CLIMB_SPEED", "YAW_RATE_MAX")
OPTIONAL_KEYS = ("XY_SPEED_MAX", "Z_SPEED_MAX")
MODEL_KEYS = (
    "MASS", "GRAVITY", "IXX", "IYY", "IZZ", "N", "HUB_X", "HUB_Y", "ROTOR_DIR",
    "HOVER_A", "HOVER_B", "I_ROTOR", "TILT_MAX", "THROTTLE_FLOOR",
    "OMEGA_TIP_LIMIT", "OMEGA_MAX", "ESC_I_MAX", "BATT_I_MAX", "MOTOR_I_MAX",
    "KT", "KE", "RM", "ETA_ESC", "ROTOR_SPINUP_TORQUE", "YAW_ZERO_COMPENSATION",
    "AUTOLAND_VZ", "DT",
)


def extract_model(c):
    """Extract controller feedforward & allocation parameters into a JSON-safe dict."""
    out = {}
    for k in MODEL_KEYS:
        v = getattr(c, k)
        out[k] = np.asarray(v).tolist() if np.ndim(v) else (bool(v) if isinstance(v, (bool, np.bool_)) else (int(v) if isinstance(v, (int, np.integer)) else float(v)))
    return out


def _model_namespace(c, model_dict):
    """Merge feedforward model dict over fallback namespace `c`, restoring array types."""
    ns = SimpleNamespace(**vars(c))
    for k, v in model_dict.items():
        setattr(ns, k, np.array(v, dtype=float) if isinstance(v, list) else v)
    return ns


# ---------------------------------------------------------------------------
# Task 1: Load and Interpolate Gain Sets (alpha in [0, 1])
# ---------------------------------------------------------------------------
def load_gains(path, c=None):
    """Load optimized gain anchors JSON and warn if aircraft inputs hash changed."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if c is not None and data.get("hash") != c.HASH:
        print("WARNING: gains were optimized for a different input file. "
              "Run: python -m solver.controller_optimize")
    return data


def gains_at(data, alpha):
    """Linearly interpolate between soft (0.0), nominal (0.5), and crisp (1.0) anchors."""
    anchors = data["anchors"]
    pts = sorted(float(k) for k in anchors)
    p0 = anchors[str(pts[0])]
    active_keys = KEYS + tuple(k for k in OPTIONAL_KEYS if k in p0)
    out = {
        key: (
            np.array([np.interp(alpha, pts, [np.atleast_1d(anchors[str(a)][key])[i] for a in pts])
                      for i in range(np.atleast_1d(p0[key]).size)])
            if isinstance(p0[key], list)
            else float(np.interp(alpha, pts, [anchors[str(a)][key] for a in pts]))
        )
        for key in active_keys
    }
    if "model" in data:
        out["_model"] = data["model"]
    return out


# ---------------------------------------------------------------------------
# Task 2: Outer Position Loop (NED Position/Velocity -> Roll/Pitch Commands)
# ---------------------------------------------------------------------------
def position_loop(c, g, cmd, x):
    """PD horizontal control in NED rotated into body (roll_cmd, pitch_cmd), clamped to TILT_MAX."""
    xy_max = g.get("XY_SPEED_MAX")
    if xy_max is not None:
        v_des = cmd[3:5] + (g["KP_POS"] / max(g["KD_POS"], 1e-6)) * (cmd[0:2] - x[0:2])
        spd = float(np.hypot(v_des[0], v_des[1]))
        if spd > xy_max:
            v_des = v_des * (xy_max / spd)
        ax, ay = g["KD_POS"] * (v_des - x[6:8])
    else:
        ax = g["KP_POS"] * (cmd[0] - x[0]) + g["KD_POS"] * (cmd[3] - x[6])
        ay = g["KP_POS"] * (cmd[1] - x[1]) + g["KD_POS"] * (cmd[4] - x[7])
    cy, sy = np.cos(x[5]), np.sin(x[5])
    pitch = -(ax * cy + ay * sy) / c.GRAVITY
    roll = (-ax * sy + ay * cy) / c.GRAVITY
    tilt = np.hypot(roll, pitch)
    if tilt > c.TILT_MAX:
        roll, pitch = roll * c.TILT_MAX / tilt, pitch * c.TILT_MAX / tilt
    return roll, pitch


# ---------------------------------------------------------------------------
# Task 3: Inner LQ Loops (Altitude & Attitude) + Spin-Up Yaw Lead Time
# ---------------------------------------------------------------------------
def lq_axis(K, error, rate, a_hat):
    """Single-axis LQ control law with actuator-lag feedback a_hat."""
    return K[0] * error - K[1] * rate - K[2] * a_hat


def altitude_loop(g, z_cmd, x, a_hat):
    """Vertical acceleration command u_z from down position error and vertical speed."""
    err = z_cmd - x[2]
    z_max = g.get("Z_SPEED_MAX")
    if z_max is not None:
        limit = z_max * g["K_ALT"][1] / max(g["K_ALT"][0], 1e-6)
        err = float(np.clip(err, -limit, limit))
    return lq_axis(g["K_ALT"], err, x[8], a_hat)


def attitude_loops(g, roll_cmd, pitch_cmd, yaw_cmd, x, a_hat):
    """Body angular-acceleration commands (u_p, u_q, u_r) with shortest-path wrapped yaw error."""
    u_p = lq_axis(g["K_ROLL"], roll_cmd - x[3], x[9], a_hat[1])
    u_q = lq_axis(g["K_PITCH"], pitch_cmd - x[4], x[10], a_hat[2])
    error = (yaw_cmd - x[5] + np.pi) % (2 * np.pi) - np.pi  # Shortest angle in [-pi, pi)
    limit = g["YAW_RATE_MAX"] * g["K_YAW"][1] / max(g["K_YAW"][0], 1e-6)
    u_r = lq_axis(g["K_YAW"], np.clip(error, -limit, limit), x[11], a_hat[3])
    return u_p, u_q, u_r


def yaw_zero_time(c):
    """Yaw lead time constant I / (2 * b * w_hover) caused by rotor spin-up torque."""
    w_hover = np.sqrt(c.MASS * c.GRAVITY / c.N / np.mean(c.HOVER_A))
    return float(c.I_ROTOR / (2 * np.mean(c.HOVER_B) * w_hover))


# ---------------------------------------------------------------------------
# Task 4: Control Allocation Mixer ([thrust, Mx, My, Mz] -> 8 Motor Throttles)
# ---------------------------------------------------------------------------
def mixer_matrix(c):
    """4xN allocation matrix mapping rotor thrusts to [total_thrust, Mx, My, Mz]."""
    ratio = c.HOVER_B / c.HOVER_A
    return np.vstack([np.ones(c.N), -c.HUB_Y, c.HUB_X, c.ROTOR_DIR * ratio])


def _thrust_bounds(c, v):
    """Compute per-rotor [tmin, tmax] thrust bounds [N] at live battery voltage v."""
    kf, kq = c.HOVER_A, c.HOVER_B
    lo, hi = np.zeros(c.N), np.full(c.N, min(c.OMEGA_TIP_LIMIT, c.OMEGA_MAX))
    limit = min(c.ESC_I_MAX, c.BATT_I_MAX / c.N)
    for _ in range(12):
        w = 0.5 * (lo + hi)
        i = kq * w * w / c.KT
        vm = c.KE * w + c.RM * i
        ok = (vm <= v) & (i <= c.MOTOR_I_MAX) & (vm * i / (v * c.ETA_ESC) <= limit)
        lo, hi = np.where(ok, w, lo), np.where(ok, hi, w)
    tmax = kf * lo * lo

    a_q, v_idle = c.RM * kq / c.KT, c.THROTTLE_FLOOR * v
    w_min = np.clip(2 * v_idle / (c.KE + np.sqrt(c.KE ** 2 + 4 * a_q * v_idle)), 0, lo)
    tmin = kf * w_min * w_min
    return tmin, tmax


def _allocate_wrench(c, wrench, tmin, tmax):
    """Allocate per-rotor thrusts with priority: collective thrust -> roll/pitch -> yaw."""
    pinv = np.linalg.pinv(mixer_matrix(c))
    total = np.clip(wrench[0], tmin.sum(), tmax.sum())
    thrust = np.clip(pinv[:, 0] * total, tmin, tmax)

    def scale_in_bounds(t, delta):
        s = 1.0
        for ti, di, low, high in zip(t, delta, tmin, tmax):
            if di > 1e-12:
                s = min(s, (high - ti) / di)
            elif di < -1e-12:
                s = min(s, (low - ti) / di)
        return t + np.clip(s, 0, 1) * delta

    thrust = scale_in_bounds(thrust, pinv[:, 1:3] @ wrench[1:3])
    thrust = scale_in_bounds(thrust, pinv[:, 3] * wrench[3])
    return thrust


def mixer(c, wrench, v_batt):
    """Convert desired [thrust, Mx, My, Mz] and battery voltage into motor throttles in [0, 1]."""
    v = max(float(v_batt), 1e-6)
    tmin, tmax = _thrust_bounds(c, v)
    thrust = _allocate_wrench(c, wrench, tmin, tmax)
    w = np.sqrt(np.maximum(thrust, 0) / c.HOVER_A)
    return np.clip((c.KE * w + c.RM * c.HOVER_B * w * w / c.KT) / v, 0, 1)


# ---------------------------------------------------------------------------
# Task 5: Stateful Flight Computer (100 Hz Step)
# ---------------------------------------------------------------------------
class Controller:
    """Closed-loop flight computer maintaining motor-lag estimate a_hat, yaw filter, and autoland."""

    def __init__(self, c, gains):
        model_dict = gains.get("_model") or gains.get("model")
        self.c = _model_namespace(c, model_dict) if model_dict else c
        self.g = gains
        self.autoland_v = getattr(c, "V_AUTOLAND", 0.0)
        self.reset()

    def reset(self):
        self.a_hat = np.zeros(4)
        self.yaw_filtered = 0.0
        self.roll_pitch_cmd = np.zeros(2)
        self.autoland = False
        self.autoland_z = None

    def step(self, x, v_batt, cmd, armed=True):
        """Compute 8 motor throttles for state x, battery voltage v_batt, and cmd."""
        c, g = self.c, self.g
        if not armed:
            self.reset()
            return np.zeros(c.N)

        # Latch low-voltage autoland once v_batt drops to autoland_v; descend at constant Vz
        if not self.autoland and self.autoland_v > 0.0 and v_batt <= self.autoland_v:
            self.autoland = True
            self.autoland_z = float(x[2])

        z_cmd = cmd[2]
        if self.autoland:
            vz = getattr(c, "AUTOLAND_VZ", 0.5)
            self.autoland_z = min(0.0, self.autoland_z + vz * c.DT)
            z_cmd = self.autoland_z

        roll_cmd, pitch_cmd = position_loop(c, g, cmd, x)
        self.roll_pitch_cmd = np.array([roll_cmd, pitch_cmd])

        u_z = altitude_loop(g, z_cmd, x, self.a_hat[0])
        if "Z_SPEED_MAX" in g:
            # Never cut collective thrust to free-fall so roll/pitch mixer keeps torque headroom
            u_z = min(u_z, 0.65 * self.c.GRAVITY)
        u_p, u_q, u_r = attitude_loops(g, roll_cmd, pitch_cmd, cmd[5], x, self.a_hat)

        tilt = max(0.5, np.cos(x[3]) * np.cos(x[4]))
        thrust = max(0.0, c.MASS * (c.GRAVITY - u_z) / tilt)

        # Feed actual vertical accel (after thrust>=0 clamp) + attitude commands into lag filter
        u = np.array([c.GRAVITY - thrust * tilt / c.MASS, u_p, u_q, u_r])
        decay = np.exp(-c.DT / max(g["TAU_ACT"], 1e-4))
        self.a_hat = decay * self.a_hat + (1 - decay) * u

        if c.ROTOR_SPINUP_TORQUE and c.YAW_ZERO_COMPENSATION:
            keep = np.exp(-c.DT / yaw_zero_time(c))
            self.yaw_filtered = keep * self.yaw_filtered + (1 - keep) * u_r
            u_r = self.yaw_filtered

        return mixer(c, np.array([thrust, c.IXX * u_p, c.IYY * u_q, c.IZZ * u_r]), v_batt)
