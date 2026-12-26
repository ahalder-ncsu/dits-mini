"""Closed-loop mission suite (M1-M15), runner, tolerance checks, and flight metrics."""
import copy
import numpy as np
from . import plant
from .controller import Controller, mixer_matrix
from .environment import Wind

HOVER = [0.0, 0.0, -10.0, 0.0, 0.0, 0.0]

BENCH_TOLERANCES = {
    "pos_m": 0.5,
    "vel_mps": 0.05,
    "att_deg": 1.0,
    "rate_dps": 0.1,
}


# ---------------------------------------------------------------------------
# Task 1: Mission Suite Definitions (M1-M15)
# ---------------------------------------------------------------------------
def _seg(t_start, cmd, armed=True):
    return (t_start, list(cmd), armed)


def _hover_cmd(x=0.0, y=0.0, z=-10.0, yaw=0.0):
    return [x, y, z, 0.0, 0.0, yaw]


MISSIONS = {
    "M1": dict(
        name="Heave Up 10m -> Down 20m -> Baseline",
        kind="step",
        init_z=-20.0,
        ticks=4800,
        settle_ticks=50,
        excursion=("z", -28.0, -12.0),
        segments=[
            _seg(0, _hover_cmd(z=-20.0)),
            _seg(100, _hover_cmd(z=-30.0)),
            _seg(1400, _hover_cmd(z=-10.0)),
            _seg(3200, _hover_cmd(z=-20.0)),
        ],
    ),
    "M2": dict(
        name="Yaw Left 90 deg -> Right 90 deg -> Baseline",
        kind="step",
        ticks=3000,
        settle_ticks=50,
        excursion=("yaw_deg", -75.0, 75.0),
        segments=[
            _seg(0, _hover_cmd(yaw=0.0)),
            _seg(100, _hover_cmd(yaw=-np.pi / 2)),
            _seg(800, _hover_cmd(yaw=0.0)),
            _seg(1200, _hover_cmd(yaw=np.pi / 2)),
            _seg(2000, _hover_cmd(yaw=0.0)),
        ],
    ),
    "M3": dict(
        name="Coupled Heave Up 10m + Yaw Left -> Heave Down 10m + Yaw Right -> Baseline",
        kind="step",
        init_z=-20.0,
        ticks=5400,
        settle_ticks=50,
        excursion=("yaw_deg", -75.0, 75.0),
        segments=[
            _seg(0, _hover_cmd(z=-20.0, yaw=0.0)),
            _seg(100, _hover_cmd(z=-30.0, yaw=-np.pi / 2)),
            _seg(1400, _hover_cmd(z=-20.0, yaw=0.0)),
            _seg(2600, _hover_cmd(z=-10.0, yaw=np.pi / 2)),
            _seg(4000, _hover_cmd(z=-20.0, yaw=0.0)),
        ],
    ),
    "M4": dict(
        name="Coupled Heave Up 10m + Yaw Right -> Heave Down 10m + Yaw Left -> Baseline",
        kind="step",
        init_z=-20.0,
        ticks=5400,
        settle_ticks=50,
        excursion=("yaw_deg", -75.0, 75.0),
        segments=[
            _seg(0, _hover_cmd(z=-20.0, yaw=0.0)),
            _seg(100, _hover_cmd(z=-30.0, yaw=np.pi / 2)),
            _seg(1400, _hover_cmd(z=-20.0, yaw=0.0)),
            _seg(2600, _hover_cmd(z=-10.0, yaw=-np.pi / 2)),
            _seg(4000, _hover_cmd(z=-20.0, yaw=0.0)),
        ],
    ),
    "M5": dict(
        name="Forward 500m -> Back 500m -> Baseline",
        kind="step",
        ticks=17000,
        settle_ticks=50,
        excursion=("x", 450.0, -450.0),
        segments=[
            _seg(0, _hover_cmd(x=0.0)),
            _seg(100, _hover_cmd(x=500.0)),
            _seg(4300, _hover_cmd(x=-500.0)),
            _seg(12000, _hover_cmd(x=0.0)),
        ],
    ),
    "M6": dict(
        name="Side Right 500m -> Left 500m -> Baseline",
        kind="step",
        ticks=17000,
        settle_ticks=50,
        excursion=("y", -450.0, 450.0),
        segments=[
            _seg(0, _hover_cmd(y=0.0)),
            _seg(100, _hover_cmd(y=500.0)),
            _seg(4300, _hover_cmd(y=-500.0)),
            _seg(12000, _hover_cmd(y=0.0)),
        ],
    ),
    "M7": dict(
        name="Diagonal Fwd+Left 500m -> Back+Right 500m -> Baseline",
        kind="step",
        ticks=17000,
        settle_ticks=50,
        excursion=("x", -300.0, 300.0),
        segments=[
            _seg(0, _hover_cmd(x=0.0, y=0.0)),
            _seg(100, _hover_cmd(x=353.6, y=-353.6)),
            _seg(4300, _hover_cmd(x=-353.6, y=353.6)),
            _seg(12000, _hover_cmd(x=0.0, y=0.0)),
        ],
    ),
    "M8": dict(
        name="Diagonal Fwd+Right 500m -> Back+Left 500m -> Baseline",
        kind="step",
        ticks=17000,
        settle_ticks=50,
        excursion=("x", -300.0, 300.0),
        segments=[
            _seg(0, _hover_cmd(x=0.0, y=0.0)),
            _seg(100, _hover_cmd(x=353.6, y=353.6)),
            _seg(4300, _hover_cmd(x=-353.6, y=-353.6)),
            _seg(12000, _hover_cmd(x=0.0, y=0.0)),
        ],
    ),
    "M9": dict(
        name="Full-Battery Hover Endurance -> Autoland -> Hard Cutoff",
        kind="autoland_endurance",
        ticks=180000,                             # 30 min max safety cap; exits 1 s after cutoff
        settle_ticks=100,
        segments=[_seg(0, HOVER)],
    ),
    "M10": dict(
        name="Rotor-1 Outage Hover at Full Pack Voltage (30s)",
        kind="rotor_outage",
        ticks=3000,
        settle_ticks=100,
        outage_rotor=0,
        outage_tick=100,
        segments=[_seg(0, HOVER)],
    ),
    "M11": dict(
        name="White-Noise Sensor Perturbations (5% -> 10% -> 15%, 20s each)",
        kind="noise_perturbation",
        ticks=6000,
        settle_ticks=100,
        noise_seed=35211,
        noise_stage_ticks=2000,
        noise_levels=(0.05, 0.10, 0.15),
        segments=[_seg(0, HOVER)],
    ),
    "M12": dict(
        name="Hover -> Disarm -> Coast -> Rearm -> Recover",
        kind="disarm_rearm",
        ticks=650,
        settle_ticks=50,
        segments=[
            _seg(0, HOVER, True),
            _seg(100, HOVER, False),
            _seg(115, HOVER, True),
        ],
    ),
    "M13": dict(
        name="5 kt Headwind + 15% Dryden Turbulence Hover Hold (30s)",
        kind="wind_hover",
        ticks=3000,
        settle_ticks=200,
        wind_steady=[-5.0 * 0.514444, 0.0, 0.0],
        wind_intensity_pct=15.0,
        segments=[_seg(0, HOVER)],
    ),
    "M14": dict(
        name="10 ft Climb, 1 mile Forward & Back, Vertical Descent",
        kind="mission_completion",
        ticks=23000,
        settle_ticks=100,
        ground_start=True,
        altitude_m=3.048,
        distance_m=1609.344,
        climb_rate_mps=0.5,
        descent_rate_mps=0.75,
        climb_end_tick=800,
        outbound_end_tick=11000,
        return_end_tick=22000,
        segments=[_seg(0, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])],
    ),
    "M15": dict(
        name="4-Axis Saturation & Recovery (T08)",
        kind="saturation",
        ticks=2000,
        settle_ticks=50,
        segments=[
            _seg(0, HOVER),
            _seg(100, [50.0, -50.0, -50.0, 0.0, 0.0, np.pi]),
            _seg(200, [0.0, 0.0, -2.0, 0.0, 0.0, 0.0]),
            _seg(300, HOVER),
        ],
    ),
}


# ---------------------------------------------------------------------------
# Task 2: Command Schedule & Helpers
# ---------------------------------------------------------------------------
def command(c, m, k):
    """Return (cmd_6d, armed) for mission m at tick k."""
    if m.get("kind") == "mission_completion":
        t = k * c.DT
        alt = m["altitude_m"]
        dist = m["distance_m"]
        t_climb, t_out, t_ret = m["climb_end_tick"], m["outbound_end_tick"], m["return_end_tick"]
        if k < t_climb:
            z = max(-alt, -m["climb_rate_mps"] * t)
            return np.array([0.0, 0.0, z, 0.0, 0.0, 0.0]), True
        if k < t_out:
            return np.array([dist, 0.0, -alt, 0.0, 0.0, 0.0]), True
        if k < t_ret:
            return np.array([0.0, 0.0, -alt, 0.0, 0.0, 0.0]), True
        z = min(0.0, -alt + m["descent_rate_mps"] * (t - t_ret * c.DT))
        return np.array([0.0, 0.0, z, 0.0, 0.0, 0.0]), True

    _, cmd, armed = [s for s in m["segments"] if s[0] <= k][-1]
    return np.array(cmd, dtype=float), bool(armed)


def hover_omega(c):
    """Steady hover rotor speeds [rad/s] at field air density."""
    wrench = np.array([c.MASS * c.GRAVITY, 0.0, 0.0, 0.0])
    return np.sqrt(np.maximum(np.linalg.pinv(mixer_matrix(c)) @ wrench, 0.0) / c.HOVER_A)


class Log(dict):
    """Append-friendly simulation log that converts to numpy arrays on finish()."""

    def add(self, **values):
        for k, v in values.items():
            self.setdefault(k, []).append(v.copy() if isinstance(v, np.ndarray) else v)

    def finish(self):
        out = {k: np.array(v) for k, v in self.items()}
        self.clear()
        return out


# ---------------------------------------------------------------------------
# Task 3: Closed-Loop Mission Runner
# ---------------------------------------------------------------------------
def _noisy_state(x, rng, level):
    """Apply zero-mean white sensor noise scaled by level * [1m, 25deg, 3m/s, 60deg/s]."""
    scale = level * np.array([
        1.0, 1.0, 1.0,
        np.radians(25.0), np.radians(25.0), np.radians(25.0),
        3.0, 3.0, 3.0,
        np.radians(60.0), np.radians(60.0), np.radians(60.0),
    ])
    out = x + rng.normal(scale=scale)
    out[5] = (out[5] + np.pi) % (2 * np.pi) - np.pi
    return out


def observe_state(m, x, k, rng):
    """Apply mission sensor perturbation if active at tick k."""
    if m.get("kind") != "noise_perturbation":
        return x
    stage_ticks = m.get("noise_stage_ticks", 2000)
    levels = m["noise_levels"]
    stage = min(len(levels) - 1, k // stage_ticks)
    return _noisy_state(x, rng, levels[stage])


def log_step(log, t, s, cmd, armed, ctrl, throttle_cmd, info):
    """Append one simulation tick to a mission Log (shared by missions.run and simulate)."""
    log.add(
        t=t, x=s.x, cmd=cmd, armed=armed,
        autoland=ctrl.autoland, cutoff=s.cutoff,
        throttle_cmd=throttle_cmd, tilt_cmd=ctrl.roll_pitch_cmd,
        **{n: info[n] for n in ("throttle", "rpm", "i_batt", "v_batt", "soc", "p_shaft", "p_elec", "wind")},
    )


def run(c, gains, name, intensity_pct=None, steady=None, per_hub_wind=True,
        rotor_model=None, dynamic_inflow=None, wake_interaction=None, wake_cg_drag=None):
    """Simulate mission `name` end-to-end and return logged arrays."""
    m = MISSIONS[name]
    c_run = copy.copy(c)
    c_run.ESC_SCALE = np.array(c.ESC_SCALE, dtype=float).copy()
    if rotor_model is not None:
        c_run.ROTOR_MODEL = rotor_model
    if dynamic_inflow is not None:
        c_run.DYNAMIC_INFLOW = bool(dynamic_inflow)
    if wake_interaction is not None:
        c_run.WAKE_INTERACTION = bool(wake_interaction)
    if wake_cg_drag is not None:
        c_run.WAKE_CG_DRAG = bool(wake_cg_drag)

    ground = bool(m.get("ground_start"))
    init_z = float(m.get("init_z", -10.0))
    x0 = np.zeros(12) if ground else np.array([0.0, 0.0, init_z] + [0.0] * 9)
    omega0 = np.zeros(c.N) if ground else hover_omega(c_run)
    s = plant.initial_state(c_run, x=x0, omega=omega0, dod=c_run.DOD_FULL)

    wind_steady = steady if steady is not None else m.get("wind_steady", c_run.WIND_STEADY_NED)
    wind_pct = intensity_pct if intensity_pct is not None else m.get("wind_intensity_pct", c_run.TURBULENCE_PCT)
    wind = Wind(
        wind_steady, wind_pct, c_run.WIND_SEED,
        c_run.WIND_REF_HEIGHT_M, c_run.WIND_SHEAR_EXP, c_run.AGL_FLOOR_M,
    )
    ctrl, log = Controller(c_run, gains), Log()
    rng = np.random.default_rng(m.get("noise_seed", 0))
    cutoff_ticks = 0

    for k in range(m["ticks"]):
        if m["kind"] == "rotor_outage" and k == m["outage_tick"]:
            c_run.ESC_SCALE[m["outage_rotor"]] = 0.0

        cmd, armed = command(c_run, m, k)
        armed = armed and not s.cutoff

        x_obs = observe_state(m, s.x, k, rng)
        throttle = ctrl.step(x_obs, s.v_batt, cmd, armed)
        hub_offsets = (plant.rotation_matrix(*s.x[3:6]) @ c_run.HUB_POS.T).T if per_hub_wind else None
        air = wind.step(-s.x[2], s.x[6:9], c_run.DT, hub_offsets_ned=hub_offsets)
        s, info = plant.step(c_run, s, throttle, armed, air)

        log_step(log, (k + 1) * c_run.DT, s, cmd, armed, ctrl, throttle, info)

        # In M9 endurance run, keep spinning 1 s after cutoff triggers to verify zero thrust/current
        if m["kind"] == "autoland_endurance" and s.cutoff:
            cutoff_ticks += 1
            if cutoff_ticks >= 100:
                break

    return log.finish()


# ---------------------------------------------------------------------------
# Task 4: Step Metrics, Mission Diagnostics & Pass/Fail Checks
# ---------------------------------------------------------------------------
def _wrapped_yaw_err_deg(yaw, yaw_cmd):
    return np.degrees((yaw - yaw_cmd + np.pi) % (2 * np.pi) - np.pi)


def _tail_errors(x, cmd, tail):
    """Max |error| over slice `tail` for position, velocity, attitude, and angular rates."""
    pos_err = float(np.abs(x[tail, :3] - cmd[tail, :3]).max())
    vel_err = float(np.abs(x[tail, 6:9] - np.column_stack([cmd[tail, 3], cmd[tail, 4], np.zeros(len(x[tail]))])).max())
    att_err = float(max(
        np.degrees(np.abs(x[tail, 3:5])).max(),
        np.abs(_wrapped_yaw_err_deg(x[tail, 5], cmd[tail, 5])).max(),
    ))
    rate_err = float(np.degrees(np.abs(x[tail, 9:12])).max())
    return pos_err, vel_err, att_err, rate_err


def _step_stats(t, sig, i0, i1, target, tol):
    """Return (rise_time_s, settle_time_s, overshoot_pct) for step from sig[i0] to target."""
    y0 = sig[i0]
    amp = target - y0
    if abs(amp) < 1e-6:
        return np.nan, np.nan, 0.0
    seg_t, seg_y = t[i0:i1], sig[i0:i1]
    frac = (seg_y - y0) / amp
    idx10 = np.flatnonzero(frac >= 0.1)
    idx90 = np.flatnonzero(frac >= 0.9)
    rise = float(seg_t[idx90[0]] - seg_t[idx10[0]]) if len(idx10) and len(idx90) else np.nan
    outside = np.flatnonzero(np.abs(seg_y - target) > tol)
    settle = float(seg_t[outside[-1] + 1] - seg_t[0]) if len(outside) and outside[-1] + 1 < len(seg_t) else (0.0 if not len(outside) else np.nan)
    overshoot = float(max(0.0, 100.0 * (np.max(frac) - 1.0)))
    return rise, settle, overshoot


def state_errors(name, log):
    """Return (pos_err_m, vel_err_mps, att_err_deg, rate_err_dps) evaluated for mission `name`."""
    m = MISSIONS[name]
    x, cmd = log["x"], log["cmd"]
    if m["kind"] in ("noise_perturbation", "wind_hover"):
        pos_e = float(np.abs((x[:, :3] - cmd[:, :3]).mean(axis=0)).max())
        vel_e = float(np.abs(x[:, 6:9].mean(axis=0)).max())
        att_e = max(float(np.degrees(np.abs(x[:, 3:5].mean(axis=0))).max()),
                    float(np.abs(_wrapped_yaw_err_deg(x[:, 5], cmd[:, 5]).mean())))
        rate_e = float(np.degrees(np.abs(x[:, 9:12].mean(axis=0))).max())
        return pos_e, vel_e, att_e, rate_e
    if m["kind"] == "mission_completion":
        t_ret = m["return_end_tick"]
        return _tail_errors(x, cmd, slice(t_ret - m["settle_ticks"], t_ret))
    if m["kind"] == "autoland_endurance":
        al_idx = np.flatnonzero(log["autoland"])
        end = int(al_idx[0]) if len(al_idx) and al_idx[0] >= 100 else len(x)
        return _tail_errors(x, cmd, slice(max(0, end - m["settle_ticks"]), end))
    return _tail_errors(x, cmd, slice(-m["settle_ticks"], None))


def metrics(c, name, log):
    """Extract extra engineering diagnostics (non-error metrics) for mission `name`."""
    m = MISSIONS[name]
    t, x, cmd = log["t"], log["x"], log["cmd"]
    out = {
        "max_speed_mps": float(np.linalg.norm(x[:, 6:9], axis=1).max()),
        "max_tilt_deg": float(np.degrees(np.linalg.norm(x[:, 3:5], axis=1)).max()),
        "max_i_batt_A": float(log["i_batt"].max()),
    }

    if m["kind"] == "step":
        axis_map = {"x": 0, "y": 1, "z": 2}
        ax = m["excursion"][0]
        sig = np.degrees(x[:, 5]) if ax == "yaw_deg" else x[:, axis_map[ax]]
        tgt = np.degrees(cmd[:, 5]) if ax == "yaw_deg" else cmd[:, axis_map[ax]]
        tol = BENCH_TOLERANCES["att_deg"] if ax == "yaw_deg" else BENCH_TOLERANCES["pos_m"]
        starts = [s[0] for s in m["segments"] if s[0] > 0]
        ends = starts[1:] + [len(t)]
        rises, settles, overs = [], [], []
        for i0, i1 in zip(starts, ends):
            r, st, ov = _step_stats(t, sig, i0, i1, tgt[i0], tol)
            rises.append(r)
            settles.append(st)
            overs.append(ov)
        out["avg_rise_time_s"] = float(np.nanmean(rises)) if np.any(np.isfinite(rises)) else np.nan
        out["avg_settle_time_s"] = float(np.nanmean(settles)) if np.any(np.isfinite(settles)) else np.nan
        out["max_overshoot_pct"] = float(np.max(overs))

    elif m["kind"] == "autoland_endurance":
        al_idx = np.flatnonzero(log["autoland"])
        cut_idx = np.flatnonzero(log["cutoff"])
        td_idx = np.flatnonzero(log["autoland"] & (x[:, 2] >= -0.05))
        out["endurance_min"] = float(t[al_idx[0]] / 60.0) if len(al_idx) else np.nan
        out["autoland_v"] = float(log["v_batt"][al_idx[0]]) if len(al_idx) else np.nan
        out["touchdown_vz_mps"] = float(abs(x[td_idx[0], 8])) if len(td_idx) else np.nan
        out["cutoff_time_min"] = float(t[cut_idx[0]] / 60.0) if len(cut_idx) else np.nan
        out["cutoff_v"] = float(log["v_batt"][cut_idx[0]]) if len(cut_idx) else np.nan

    elif m["kind"] == "rotor_outage":
        out["min_alt_m"] = float((-x[:, 2]).min())
        out["max_rate_dps"] = float(np.degrees(np.abs(x[:, 9:12])).max())

    elif m["kind"] == "noise_perturbation":
        stage_ticks = m.get("noise_stage_ticks", 2000)
        for i, pct in enumerate(m["noise_levels"]):
            sl = slice(i * stage_ticks, (i + 1) * stage_ticks)
            tag = int(round(pct * 100))
            out[f"rms_pos_{tag}pct_m"] = float(np.sqrt(np.mean((x[sl, :3] - cmd[sl, :3]) ** 2)))

    elif m["kind"] == "disarm_rearm":
        out["max_alt_drop_m"] = float(max(0.0, x[100:, 2].max() - (-10.0)))
        out["peak_descent_mps"] = float(x[100:, 8].max())
        out["min_rpm"] = float(log["rpm"][100:130].min())
        outside = np.flatnonzero(np.abs(x[115:, 2] - (-10.0)) > BENCH_TOLERANCES["pos_m"])
        out["recovery_time_s"] = float(t[115 + outside[-1] + 1] - t[115]) if len(outside) and 115 + outside[-1] + 1 < len(t) else 0.0

    elif m["kind"] == "wind_hover":
        tail = slice(-m["settle_ticks"], None)
        pos_err = np.linalg.norm(x[:, :3] - cmd[:, :3], axis=1)
        outside = np.flatnonzero(pos_err > BENCH_TOLERANCES["pos_m"])
        out["settling_time_s"] = float(t[outside[-1] + 1]) if len(outside) and outside[-1] + 1 < len(t) else 0.0
        out["rms_pos_m"] = float(np.sqrt(np.mean((x[tail, :3] - cmd[tail, :3]) ** 2)))

    elif m["kind"] == "mission_completion":
        t_desc = m["return_end_tick"] * c.DT
        td = np.flatnonzero((t > t_desc) & (x[:, 2] >= -0.05))
        out["energy_wh"] = float(np.sum(log["v_batt"] * log["i_batt"]) * c.DT / 3600.0)
        out["touchdown_vz_mps"] = float(abs(x[td[0], 8])) if len(td) else float(abs(x[-1, 8]))

    elif m["kind"] == "saturation":
        outside = np.flatnonzero(np.abs(x[300:, :3] - cmd[300:, :3]).max(axis=1) > BENCH_TOLERANCES["pos_m"])
        out["recovery_time_s"] = float(t[300 + outside[-1] + 1] - t[300]) if len(outside) and 300 + outside[-1] + 1 < len(t) else 0.0

    return out


def error_tolerances(name):
    """Return active pass/fail tolerance strings (pos, vel, att, rate) for mission `name`."""
    m = MISSIONS[name]
    tol = BENCH_TOLERANCES
    kind = m["kind"]
    pos_s = f"{tol['pos_m']:g} m"
    vel_s = f"{tol['vel_mps']:g} m/s"
    att_s = f"{tol['att_deg']:g} deg"
    rate_s = f"{tol['rate_dps']:g} deg/s"

    if kind in ("step", "disarm_rearm", "mission_completion", "saturation"):
        return pos_s, vel_s, att_s, rate_s
    if kind == "rotor_outage":
        return "N/A", vel_s, "N/A", rate_s
    if kind == "noise_perturbation":
        return "N/A", vel_s, att_s, "N/A"
    if kind == "wind_hover":
        wind_speed = float(np.linalg.norm(m.get("wind_steady", [0.0, 0.0, 0.0])))
        vel_lim = 0.10 * wind_speed if wind_speed > 0 else tol["vel_mps"]
        return "N/A", f"{vel_lim:.3f} m/s", att_s, "N/A"
    return "N/A", "N/A", "N/A", "N/A"


def check(c, name, log):
    """Evaluate safety invariants and BENCH_TOLERANCES pass/fail checks for mission `name`."""
    m = MISSIONS[name]
    x, cmd, thr = log["x"], log["cmd"], log["throttle"]
    tol = BENCH_TOLERANCES
    out = {
        "finite": bool(np.isfinite(x).all()),
        "current_limit": bool(log["i_batt"].max() <= c.BATT_I_MAX + 1e-8),
        "tilt_cmd_limit": bool(np.linalg.norm(log["tilt_cmd"], axis=1).max() <= c.TILT_MAX + 1e-9),
    }
    tail = slice(-m["settle_ticks"], None)

    if m["kind"] == "step":
        ax, lo_req, hi_req = m["excursion"]
        sig = np.degrees(x[:, 5]) if ax == "yaw_deg" else x[:, {"x": 0, "y": 1, "z": 2}[ax]]
        out["reaches_targets"] = bool(sig.min() <= min(lo_req, hi_req) and sig.max() >= max(lo_req, hi_req))
        p, v, a, r = _tail_errors(x, cmd, tail)
        out["settled_pos"] = p <= tol["pos_m"]
        out["settled_vel"] = v <= tol["vel_mps"]
        out["settled_att"] = a <= tol["att_deg"]
        out["settled_rate"] = r <= tol["rate_dps"]

    elif m["kind"] == "autoland_endurance":
        al_idx = np.flatnonzero(log["autoland"])
        cut_idx = np.flatnonzero(log["cutoff"])
        td_idx = np.flatnonzero(log["autoland"] & (x[:, 2] >= -0.05))
        out["autoland_engaged"] = bool(len(al_idx) > 0)
        out["landed_safely"] = bool(len(td_idx) > 0 and abs(x[td_idx[0], 8]) <= 1.0)
        out["cutoff_triggered"] = bool(len(cut_idx) > 0)
        out["cutoff_stops_motors"] = bool(len(cut_idx) > 0 and not thr[cut_idx[0] + 1:].any())

    elif m["kind"] == "rotor_outage":
        _, v, _, r = _tail_errors(x, cmd, tail)
        out["airborne"] = bool(x[-1, 2] < -1.0)
        out["settled_vel"] = v <= tol["vel_mps"]
        out["settled_rate"] = r <= tol["rate_dps"]

    elif m["kind"] == "noise_perturbation":
        out["mean_vel"] = bool(np.abs(x[:, 6:9].mean(axis=0)).max() <= tol["vel_mps"])
        att_mean = max(
            float(np.degrees(np.abs(x[:, 3:5].mean(axis=0))).max()),
            float(np.abs(_wrapped_yaw_err_deg(x[:, 5], cmd[:, 5]).mean())),
        )
        out["mean_att"] = bool(att_mean <= tol["att_deg"])

    elif m["kind"] == "disarm_rearm":
        out["disarm_then_rearm"] = bool(not thr[100:115].any() and thr[115:].any())
        p, v, a, r = _tail_errors(x, cmd, tail)
        out["settled_pos"] = p <= tol["pos_m"]
        out["settled_vel"] = v <= tol["vel_mps"]
        out["settled_att"] = a <= tol["att_deg"]
        out["settled_rate"] = r <= tol["rate_dps"]

    elif m["kind"] == "wind_hover":
        wind_speed = float(np.linalg.norm(m.get("wind_steady", c.WIND_STEADY_NED)))
        vel_lim = 0.10 * wind_speed if wind_speed > 0 else tol["vel_mps"]
        out["mean_vel"] = bool(np.abs(x[:, 6:9].mean(axis=0)).max() <= vel_lim)
        att_mean = max(
            float(np.degrees(np.abs(x[:, 3:5].mean(axis=0))).max()),
            float(np.abs(_wrapped_yaw_err_deg(x[:, 5], cmd[:, 5]).mean())),
        )
        out["mean_att"] = bool(att_mean <= tol["att_deg"])

    elif m["kind"] == "mission_completion":
        t_climb, t_out, t_ret = m["climb_end_tick"], m["outbound_end_tick"], m["return_end_tick"]
        out["reached_climb"] = bool((-x[:t_climb, 2]).max() >= m["altitude_m"] - tol["pos_m"])
        out["reached_distance"] = bool(x[t_climb:t_out, 0].max() >= m["distance_m"] - tol["pos_m"])
        p, v, a, r = _tail_errors(x, cmd, slice(t_ret - m["settle_ticks"], t_ret))
        out["hover_settled"] = bool(p <= tol["pos_m"] and v <= tol["vel_mps"] and a <= tol["att_deg"] and r <= tol["rate_dps"])
        out["landed_at_origin"] = bool(abs(x[-1, 2]) < 0.05 and np.linalg.norm(x[-1, :2]) <= tol["pos_m"])

    elif m["kind"] == "saturation":
        p, v, a, r = _tail_errors(x, cmd, tail)
        out["settled_pos"] = p <= tol["pos_m"]
        out["settled_vel"] = v <= tol["vel_mps"]
        out["settled_att"] = a <= tol["att_deg"]
        out["settled_rate"] = r <= tol["rate_dps"]

    return {k: bool(v) for k, v in out.items()}
