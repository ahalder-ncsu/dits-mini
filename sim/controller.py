"""Flight computer (100 Hz). Reads only the input file values and the gains file.

  Controller.step
    position_loop   x, y  -> roll_cmd, pitch_cmd        (outer, PD)
    altitude_loop   z     -> u_z                         (LQ)
    attitude_loops  roll, pitch, yaw -> u_p, u_q, u_r    (inner, LQ)
    actuator estimate a_hat (motor lag)
    mixer           thrust, moments, v_batt -> throttles

cmd = [x, y, z, vx, vy, yaw]  (NED, m, m/s, rad)"""
import json
import numpy as np

KEYS = ("K_ROLL", "K_PITCH", "K_YAW", "K_ALT", "TAU_ACT", "KP_POS", "KD_POS",
        "PILOT_CLIMB_SPEED", "YAW_RATE_MAX")


def load_gains(path, c=None):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if c is not None and data.get("hash") != c.HASH:
        print("WARNING: gains were optimized for a different input file. "
              "Run: python -m solver.controller_optimize")
    return data


def gains_at(data, alpha):
    """Interpolate between the soft (0), nominal (0.5) and crisp (1) gain sets."""
    anchors = data["anchors"]
    pts = sorted(float(k) for k in anchors)
    return {key: (np.array([np.interp(alpha, pts, [np.atleast_1d(anchors[str(a)][key])[i] for a in pts])
                            for i in range(np.atleast_1d(anchors[str(pts[0])][key]).size)])
                  if isinstance(anchors[str(pts[0])][key], list)
                  else float(np.interp(alpha, pts, [anchors[str(a)][key] for a in pts])))
            for key in KEYS}


def position_loop(c, g, cmd, x, tilt_max=None):
    ax = g["KP_POS"] * (cmd[0] - x[0]) + g["KD_POS"] * (cmd[3] - x[6])
    ay = g["KP_POS"] * (cmd[1] - x[1]) + g["KD_POS"] * (cmd[4] - x[7])
    cy, sy = np.cos(x[5]), np.sin(x[5])
    pitch = -(ax * cy + ay * sy) / c.GRAVITY
    roll = (-ax * sy + ay * cy) / c.GRAVITY
    tilt, limit = np.hypot(roll, pitch), c.TILT_MAX if tilt_max is None else tilt_max
    if tilt > limit:
        roll, pitch = roll * limit / tilt, pitch * limit / tilt
    return roll, pitch


def lq_axis(K, error, rate, a_hat):
    return K[0] * error - K[1] * rate - K[2] * a_hat


def altitude_loop(g, z_cmd, x, a_hat):
    return lq_axis(g["K_ALT"], z_cmd - x[2], x[8], a_hat)


def attitude_loops(g, roll_cmd, pitch_cmd, yaw_cmd, x, a_hat):
    u_p = lq_axis(g["K_ROLL"], roll_cmd - x[3], x[9], a_hat[1])
    u_q = lq_axis(g["K_PITCH"], pitch_cmd - x[4], x[10], a_hat[2])
    error = (yaw_cmd - x[5] + np.pi) % (2 * np.pi) - np.pi
    limit = g["YAW_RATE_MAX"] * g["K_YAW"][1] / max(g["K_YAW"][0], 1e-6)
    u_r = lq_axis(g["K_YAW"], np.clip(error, -limit, limit), x[11], a_hat[3])
    return u_p, u_q, u_r


def yaw_zero_time(c):
    """Spin-up torque makes yaw moment = 2 b w dw + I dw/dt, a lead of I / (2 b w) seconds."""
    w_hover = np.sqrt(c.MASS * c.GRAVITY / c.N / np.mean(c.HOVER_A))
    return float(c.I_ROTOR / (2 * np.mean(c.HOVER_B) * w_hover))


def mixer_matrix(c):
    ratio = c.HOVER_B / c.HOVER_A
    return np.vstack([np.ones(c.N), -c.HUB_Y, c.HUB_X, c.ROTOR_DIR * ratio])


def mixer(c, wrench, v_batt):
    """[thrust, Mx, My, Mz] -> throttles. Priority: thrust, then roll/pitch, then yaw."""
    v = max(float(v_batt), 1e-6)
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
    pinv = np.linalg.pinv(mixer_matrix(c))
    total = np.clip(wrench[0], tmin.sum(), tmax.sum())
    thrust = np.clip(pinv[:, 0] * total, tmin, tmax)

    def add(t, delta):
        s = 1.0
        for ti, di, low, high in zip(t, delta, tmin, tmax):
            if di > 1e-12:
                s = min(s, (high - ti) / di)
            elif di < -1e-12:
                s = min(s, (low - ti) / di)
        return t + np.clip(s, 0, 1) * delta

    thrust = add(thrust, pinv[:, 1:3] @ wrench[1:3])
    thrust = add(thrust, pinv[:, 3] * wrench[3])
    w = np.sqrt(np.maximum(thrust, 0) / kf)
    return np.clip((c.KE * w + c.RM * kq * w * w / c.KT) / v, 0, 1)


class Controller:
    def __init__(self, c, gains):
        self.c, self.g = c, gains
        self.reset()

    def reset(self):
        self.a_hat = np.zeros(4)
        self.yaw_filtered = 0.0
        self.roll_pitch_cmd = np.zeros(2)

    def step(self, x, v_batt, cmd, armed=True):
        c, g = self.c, self.g
        if not armed:
            self.reset()
            return np.zeros(c.N)
        roll_cmd, pitch_cmd = position_loop(c, g, cmd, x)
        self.roll_pitch_cmd = np.array([roll_cmd, pitch_cmd])
        u_z = altitude_loop(g, cmd[2], x, self.a_hat[0])
        u_p, u_q, u_r = attitude_loops(g, roll_cmd, pitch_cmd, cmd[5], x, self.a_hat)
        tilt = max(0.5, np.cos(x[3]) * np.cos(x[4]))
        thrust = max(0.0, c.MASS * (c.GRAVITY - u_z) / tilt)
        u = np.array([c.GRAVITY - thrust * tilt / c.MASS, u_p, u_q, u_r])
        decay = np.exp(-c.DT / max(g["TAU_ACT"], 1e-4))
        self.a_hat = decay * self.a_hat + (1 - decay) * u
        if c.ROTOR_SPINUP_TORQUE and c.YAW_ZERO_COMPENSATION:     # low-pass cancels the lead
            keep = np.exp(-c.DT / yaw_zero_time(c))
            self.yaw_filtered = keep * self.yaw_filtered + (1 - keep) * u_r
            u_r = self.yaw_filtered
        return mixer(c, np.array([thrust, c.IXX * u_p, c.IYY * u_q, c.IZZ * u_r]), v_batt)
