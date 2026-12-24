"""The 14 runs of the dits-portable mission suite, and the closed-loop runner."""
import numpy as np
from . import plant
from .controller import Controller
from .environment import Wind

HOVER = [0, 0, -10, 0, 0, 0]


def hold(*steps):
    return [(t, list(cmd), armed) for t, cmd, armed in steps]


def step_return(there, t_back):
    return hold((0, HOVER, True), (100, there, True), (t_back, HOVER, True))


WAYPOINTS = [(1, 0, 0, -0.3, 0), (2, 0, 0, -0.6, 0), (4, 0, 0, -1, 0), (9, 3, 0, -1, 0),
             (10, 3, 2, -1, 30), (11, 3, 2, -1, 60), (1e9, 3, 2, -1, 90)]

STILL = hold((0, HOVER, True))
SEEDED = dict(seed=35209, sigma=[.15, .15, .08, .03, .03, .05, .1, .1, .05, .02, .02, .02], v_bias=0.2)
MISSIONS = {
    "T00_hover": dict(ticks=500, segments=STILL),
    "T01_climb": dict(ticks=1300, segments=step_return([0, 0, -11, 0, 0, 0], 700)),
    "T02_north_step": dict(ticks=3100, segments=step_return([3, 0, -10, 0, 0, 0], 1600)),
    "T03_east_step": dict(ticks=3100, segments=step_return([0, 3, -10, 0, 0, 0], 1600)),
    "T04_yaw_step": dict(ticks=1300, segments=step_return([0, 0, -10, 0, 0, np.pi / 2], 700)),
    "T05_forward_brake": dict(ticks=1000, segments=hold(
        (0, HOVER, True), (100, [0, 0, -10, 3, 0, 0], True), (400, [9, 0, -10, 0, 0, 0], True)),
        ramp=(100, 400, 0, 3.0)),
    "T06_waypoints": dict(ticks=1200, waypoints=True, ground_start=True),
    "T07_battery_nominal": dict(ticks=500, segments=STILL),
    "T07_battery_low": dict(ticks=500, segments=STILL, dod=0.6),
    "T07_battery_cutoff": dict(ticks=500, segments=STILL, dod=0.99),
    "T08_saturation": dict(ticks=500, segments=hold(
        (0, HOVER, True), (100, [50, -50, -50, 0, 0, np.pi], True),
        (200, [0, 0, -2, 0, 0, 0], True), (300, HOVER, True))),
    "T09_nominal": dict(ticks=500, segments=STILL),
    "T09_perturbed": dict(ticks=500, segments=STILL, **SEEDED),
    "T10_disarm_rearm": dict(ticks=300, segments=hold((0, HOVER, True), (100, HOVER, False), (125, HOVER, True))),
}


def command(c, m, k):
    t = k * c.DT
    if m.get("waypoints"):
        wp = next(w for w in WAYPOINTS if t < w[0])
        return np.array([wp[1], wp[2], wp[3], 0, 0, np.radians(wp[4])]), True
    start, cmd, armed = [s for s in m["segments"] if s[0] <= k][-1]
    cmd = np.array(cmd, dtype=float)
    if "ramp" in m:
        first, last, index, speed = m["ramp"]
        if first <= k < last:
            cmd[index] += (k - start) * c.DT * speed
    return cmd, armed


def hover_omega(c, x_z=-10.0):
    wrench = np.array([c.MASS * c.GRAVITY, 0, 0, 0])
    from .controller import mixer_matrix
    return np.sqrt(np.maximum(np.linalg.pinv(mixer_matrix(c)) @ wrench, 0) / c.HOVER_A)


class Log(dict):
    """Lists while running, arrays after finish()."""

    def add(self, **values):
        for k, v in values.items():
            self.setdefault(k, []).append(np.copy(v))

    def finish(self):
        return {k: np.array(v) for k, v in self.items()}


def run(c, gains, name, level=None, steady=None):
    m = MISSIONS[name]
    x = np.zeros(12)
    if not m.get("ground_start"):
        x[2] = -10.0
    bias = 0.0
    if "seed" in m:
        rng = np.random.default_rng(m["seed"])
        x = x + rng.normal(scale=m["sigma"])
        bias = rng.normal(scale=m["v_bias"])
    s = plant.initial_state(c, x=x, omega=hover_omega(c), dod=m.get("dod", c.DOD_FULL))
    wind = Wind(c.WIND_STEADY_NED if steady is None else steady,
                c.TURBULENCE if level is None else level, c.WIND_SEED)
    ctrl, log = Controller(c, gains), Log()
    for k in range(m["ticks"]):
        cmd, armed = command(c, m, k)
        armed = armed and not s.cutoff
        throttle = ctrl.step(s.x, max(s.v_batt + bias, 0), cmd, armed)
        air = wind.step(-s.x[2], s.x[6:9], c.DT)
        s, info = plant.step(c, s, throttle, armed, air)
        log.add(t=(k + 1) * c.DT, x=s.x, cmd=cmd, armed=armed, throttle_cmd=throttle,
                tilt_cmd=ctrl.roll_pitch_cmd, **{n: info[n] for n in (
                    "throttle", "rpm", "i_batt", "v_batt", "soc", "p_shaft", "p_elec", "wind")})
    return log.finish()


def check(c, name, log):
    """Pass criteria from the repo's mission suite. Returns {check: bool}."""
    x, thr = log["x"], log["throttle"]
    out = {"finite": bool(np.isfinite(x).all()),
           "current_limit": bool(log["i_batt"].max() <= c.BATT_I_MAX + 1e-8),
           "tilt_cmd_limit": bool(np.linalg.norm(log["tilt_cmd"], axis=1).max() <= c.TILT_MAX + 1e-9)}
    start = np.array([0, 0, -10.0])
    if name == "T00_hover":
        out["holds_position"] = np.abs(x[:, :3] - start).max() < 0.5
    steps = {"T01_climb": (2, -10, -0.7, 0.4, 700), "T02_north_step": (0, 0, 2.2, 0.5, 1600),
             "T03_east_step": (1, 0, 2.2, 0.5, 1600), "T04_yaw_step": (5, 0, 1.2, 0.35, 700)}
    if name in steps:
        axis, base, excursion, residual, back = steps[name]
        d = x[:, axis] - base
        out["reaches_step"] = (np.sign(excursion) * d[100:back]).max() >= abs(excursion)
        out["returns"] = abs(d[-1]) < residual
    if name == "T05_forward_brake":
        out["forward_and_brake"] = x[100:400, 6].max() > 1.5 and abs(x[-1, 6]) < 0.5
    if name == "T07_battery_low":
        out["holds_height"] = np.abs(x[:, 2] + 10).max() < 0.5
    if name == "T07_battery_cutoff":
        out["cutoff_stops_motors"] = not thr[1:].any()
    if name.startswith("T09"):
        out["recovers_hover"] = np.linalg.norm(x[-1, :3] - start) < 0.6
    if name == "T10_disarm_rearm":
        out["disarm_then_rearm"] = not thr[100:125].any() and thr[125:].any()
    return {k: bool(v) for k, v in out.items()}
