"""Gain optimizer.  Run:  python -m solver.controller_optimize

Stage 1, per axis (roll, pitch, yaw, alt) and per tier (soft, nominal, crisp):
  variables   log10 of the 3 LQR state weights (R = 1), bounded by LOG_Q_BOUNDS
  objective   J = 0.50 wc/wc_ref + 0.35 throttle_noise/limit + 0.15 Ka/1.5
  constraints stability, disk margin, disturbance peak, damping, vibration (hard),
              rejection bandwidth, command bandwidth, phase delay (soft targets)
  solver      100-point grid, then 3 Nelder-Mead phases
Stage 2: four 1-D bisections on the nonlinear plant (Kd, Kp, climb speed, yaw rate).
"""
import argparse
import json
from datetime import datetime
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.optimize import minimize
from scipy.signal import tf2ss
from sim import config, plant
from sim.controller import Controller, mixer
from sim.missions import Log, hover_omega

AXES = ("roll", "pitch", "yaw", "alt")
TIERS = ("soft", "nominal", "crisp")
W = np.logspace(-1.0, 2.75, 420)


def linear_plant(c):
    """Hover linearisation: motor time constant, damping, throttle per unit acceleration."""
    w = hover_omega(c)
    c_rot = np.mean(c.KT * c.KE / c.RM + 2 * c.HOVER_B * w)
    tau = float(c.I_ROTOR / c_rot)

    def state_dot(i, value):
        x = np.zeros(12)
        x[2], x[i] = -2.0, value
        body = plant.rotation_matrix(*x[3:6]).T @ x[6:9]
        mu2, lam = plant.rotor_inflow(c, body, x[9:12], w)
        t, q = plant.rotor_loads(c, *plant.rotor_coefficients(c, mu2, lam), w, c.RHO)
        torque = np.array([-np.sum(c.HUB_Y * t), np.sum(c.HUB_X * t), np.sum(c.ROTOR_DIR * q)])
        return plant.derivative(c, x, t.sum(), torque, np.zeros(3), c.RHO)[i]

    d = {a: float(max(0.0, -(state_dot(i, 1e-4) - state_dot(i, -1e-4)) / 2e-4))
         for a, i in zip(AXES, (9, 10, 11, 8))}

    def sensitivity(i, scale, du=1e-3):
        plus = np.array([c.MASS * c.GRAVITY, 0, 0, 0.0])
        minus = plus.copy()
        plus[i] += scale * du
        minus[i] -= scale * du
        return float(np.max(np.abs(mixer(c, plus, c.V_NOM) - mixer(c, minus, c.V_NOM))) / (2 * du))

    g_thr = {a: sensitivity(i, s) for a, i, s in zip(AXES, (1, 2, 3, 0), (c.IXX, c.IYY, c.IZZ, c.MASS))}
    # yaw zero from spin-up reaction torque: M = 2 b w dw + I dw/dt
    zero = {a: 0.0 for a in AXES}
    if c.ROTOR_SPINUP_TORQUE and not c.YAW_ZERO_COMPENSATION:     # compensated: lead cancels
        zero["yaw"] = float(np.mean(c.I_ROTOR / (2 * c.HOVER_B * w)))
    return dict(tau=tau, d=d, g_thr=g_thr, zero=zero)


def lqr(c, log_q, d, tau):
    A = np.array([[0, 1, 0], [0, -d, 1], [0, 0, -1 / tau]])
    B = np.array([[0], [0], [1 / tau]])
    q = np.clip(log_q, *c.LOG_Q_BOUNDS)
    P = solve_continuous_are(A, B, np.diag(10.0 ** q), np.eye(1))
    return (B.T @ P).ravel()


def crossing(y, target, direction):
    """First frequency where y crosses target going `direction` (log interpolation)."""
    if direction == "up":
        i = np.flatnonzero((y[:-1] < target) & (y[1:] >= target))
        if len(i) == 0:
            return float(W[0] if y[0] >= target else W[-1])
    else:
        i = np.flatnonzero((y[:-1] > target) & (y[1:] <= target))
        if len(i) == 0:
            return float(W[-1] if y[-1] > target else W[0])
    i = i[0]
    f = np.clip((target - y[i]) / (y[i + 1] - y[i]), 0, 1)
    return float(np.exp(np.log(W[i]) + f * (np.log(W[i + 1]) - np.log(W[i]))))


def analyse(c, axis, K, lin):
    """Frequency-domain metrics of one closed loop (definitions from dits-portable)."""
    d, tau, z = lin["d"][axis], lin["tau"], lin["zero"][axis]
    K1, K2, Ka = K
    D, s = c.CTRL_DELAY_S, 1j * W
    num = np.polymul(np.polymul([K2, K1], [D * D / 12, -D / 2, 1]), [z, 1])
    den = np.polymul(np.polymul([tau, 1 + Ka], [1, d, 0]), [D * D / 12, D / 2, 1])
    poles = np.roots(np.polyadd(den, num))
    max_real = float(poles.real.max())
    osc = poles[np.abs(poles.imag) > 1e-5]
    lead = (tau * s + 1) / (tau * s + 1 + Ka)
    G = np.exp(-D * s) * (1 + z * s) / ((tau * s + 1) * s * (s + d))
    L = lead * (K1 + K2 * s) * G
    S = 1 / (1 + L)
    T, T_cmd = L * S, K1 * lead * G * S
    phase = np.degrees(np.unwrap(np.angle(T_cmd)))
    mag = 20 * np.log10(np.maximum(np.abs(T_cmd), 1e-12))
    w180 = crossing(phase, -180, "down")
    gain_180 = np.interp(np.log(w180), np.log(W), mag)
    bw = min(crossing(phase, -135, "down"), crossing(mag, gain_180 + 6, "down"), crossing(mag, -3, "down"))
    phase_2x = np.interp(np.log(min(2 * w180, W[-1])), np.log(W), phase)
    high = W >= 2 * np.pi * c.VIB_FREQ_HZ
    return dict(
        max_real=max_real,
        disk_margin=float(1 / max(np.max(np.abs(S - 0.5)), 1e-9)) if max_real < -0.02 else 0.0,
        drp_db=float(20 * np.log10(max(np.max(np.abs(S)), 1e-9))),
        zeta_min=float(np.min(-osc.real / np.abs(osc))) if len(osc) else 1.0,
        zeta_eff=float(K2 / (2 * np.sqrt(max(K1, 1e-9)))),
        T_vib_db=float(20 * np.log10(max(np.max(np.abs(T[high])), 1e-12))),
        throttle_noise=float(np.max(np.abs(lin["g_thr"][axis] * K2 * lead[high] * S[high])) * c.VIB_AMP),
        drb=crossing(np.abs(S), 1 / np.sqrt(2), "up"), bw=float(bw),
        tau_p=float(max(0.0, -(phase_2x + 180) * np.pi / 180 / max(2 * w180, 1e-6))),
        wc=crossing(np.abs(L), 1.0, "down"), Ka=float(Ka))


def constraints(c, axis, tier, m):
    """List of (name, value, limit, violation, is_hard). Violation is 0 when satisfied."""
    sp = {k: v[TIERS.index(tier)] for k, v in c.AXIS_SPECS[axis].items()}
    over = lambda v, lim: max(0.0, (v - lim) / abs(lim))
    under = lambda v, lim: max(0.0, (lim - v) / abs(lim))
    return [("stability max Re <=", m["max_real"], -0.05, max(0.0, (m["max_real"] + 0.05) * 5), True),
            ("disk margin >=", m["disk_margin"], c.DISK_MARGIN_MIN, under(m["disk_margin"], c.DISK_MARGIN_MIN), True),
            ("disturbance peak dB <=", m["drp_db"], c.DRP_MAX_DB, over(m["drp_db"], c.DRP_MAX_DB), True),
            ("min damping >=", m["zeta_min"], c.ZETA_MIN, under(m["zeta_min"], c.ZETA_MIN), True),
            ("effective damping <=", m["zeta_eff"], c.ZETA_EFF_MAX, over(m["zeta_eff"], c.ZETA_EFF_MAX), True),
            ("vibration gain dB <=", m["T_vib_db"], sp["T_vib_max"], over(m["T_vib_db"], sp["T_vib_max"]), True),
            ("throttle noise <=", m["throttle_noise"], sp["vib_thr_max"], over(m["throttle_noise"], sp["vib_thr_max"]), True),
            ("rejection bandwidth >=", m["drb"], sp["drb_min"], under(m["drb"], sp["drb_min"]), False),
            ("command bandwidth >=", m["bw"], sp["bw_min"], under(m["bw"], sp["bw_min"]), False),
            ("phase delay s <=", m["tau_p"], sp["tau_p_max"], over(m["tau_p"], sp["tau_p_max"]), False)]


def optimize_axis(c, axis, tier, lin):
    sp = {k: v[TIERS.index(tier)] for k, v in c.AXIS_SPECS[axis].items()}
    trace = []

    def evaluate(x):
        K = lqr(c, x, lin["d"][axis], lin["tau"])
        m = analyse(c, axis, K, lin)
        rows = constraints(c, axis, tier, m)
        hard = max(r[3] for r in rows if r[4])
        soft = max(r[3] for r in rows if not r[4])
        J = 0.5 * m["wc"] / sp["wc_ref"] + 0.35 * m["throttle_noise"] / sp["vib_thr_max"] + 0.15 * m["Ka"] / 1.5
        return hard, soft, J, K, m, rows

    def grid_score(x):
        h, s, J = evaluate(x)[:3]
        return 1e3 * h + 50 * s + J

    grid = [np.array([a, b, g]) for a in np.linspace(0, 4, 5) for b in np.linspace(-1.5, 2, 5)
            for g in np.linspace(-2.5, 0.5, 4)]
    start = x = min(grid, key=grid_score)
    phases = [(lambda h, s, J: h * h + 1e-3 * s + 1e-5 * J, 60, 1e-5),
              (lambda h, s, J: s + 500 * h * h + 50 * h + 1e-3 * J, 100, 1e-4),
              (lambda h, s, J: J + 2000 * h * h + 100 * h + 500 * s * s + 40 * s, 140, 1e-4)]
    for i, (cost, iterations, tol) in enumerate(phases):
        def record(y, phase=i + 1):
            h, s, J = evaluate(y)[:3]
            trace.append((phase, J, h, s))

        if i == 0 and evaluate(x)[0] <= 1e-6:
            continue
        x = minimize(lambda y: cost(*evaluate(y)[:3]), x, method="Nelder-Mead",
                     bounds=[c.LOG_Q_BOUNDS] * 3, callback=record,
                     options=dict(maxiter=iterations, xatol=5e-3, fatol=tol)).x
    hard, soft, J, K, m, rows = evaluate(x)
    lo, hi = c.LOG_Q_BOUNDS
    at_bound = [n for n, v in zip(("q_pos", "q_rate", "q_act"), x) if v - lo < 0.02 or hi - v < 0.02]
    return dict(K=K, log_q=x, start_K=evaluate(start)[3], start_log_q=start, J=J, trace=trace,
                rows=rows, at_bound=at_bound, hard=hard, soft=soft)


def manoeuvre(c, g, kind, value, seconds):
    """Nonlinear closed-loop test for stage 2 (ported from dits-portable).
    Returns the log; kind is speed, position, climb or yaw, value is the climb or yaw rate."""
    s = plant.initial_state(c, x=[0, 0, -10, 0, 0, 0, 0, 0, 0, 0, 0, 0], omega=hover_omega(c), dod=c.DOD_NOM)
    load = c.HOVER_B * hover_omega(c) ** 2 / c.KT + c.MOTOR_I_IDLE
    duty = (c.KE * hover_omega(c) + c.RM * load) / s.v_batt
    s.v_batt = max(c.V_MIN + 1, s.v_batt - np.sum(duty * load / c.ETA_ESC) * plant.pack_resistance(c))
    ctrl, log, z_target, yaw_target = Controller(c, g), Log(), -10.0, 0.0
    yaw_gain = max(g["K_YAW"][0] / max(g["K_YAW"][1], 1e-6), 1e-3)
    for k in range(int(round(seconds / c.DT))):
        t = k * c.DT
        cmd = np.array([s.x[0], s.x[1], -10.0, 0, 0, 0])
        if kind == "speed":
            cmd[3] = c.PILOT_SPEED if 0.3 <= t < 3.3 else 0.0
        elif kind == "position":
            cmd[:2] = c.POS_STEP_M if t >= 0.3 else 0.0, 0.0
        elif kind == "climb":
            z_target -= value * c.DT if 1.5 <= t < 4.0 else 0.0
            cmd[2], cmd[3] = z_target, c.PILOT_SPEED
        elif kind == "yaw":
            cmd[:2] = 0.0
            if 0.3 <= t < 2.3:
                yaw_target += value * c.DT
                error = (yaw_target - s.x[5] + np.pi) % (2 * np.pi) - np.pi
                yaw_target = s.x[5] + np.clip(error, -value / yaw_gain, value / yaw_gain)
            cmd[5] = yaw_target
        thr = ctrl.step(s.x, s.v_batt, cmd)
        s, info = plant.step(c, s, thr)
        log.add(t=t, x=s.x, cmd_thr=thr, thr=info["throttle"], i=info["i_batt"], tilt=ctrl.roll_pitch_cmd)
    return log.finish()


def limits_ok(c, log, tilt_check=True, after=0.0):
    """Common pass conditions. Returns the list of failed names."""
    m = log["t"] >= after
    tests = {"throttle_max": log["cmd_thr"][m].max() <= c.OPT_THR_MAX,
             "throttle_min": log["cmd_thr"][m].min() >= c.OPT_THR_MIN,
             "esc_cutoff": log["thr"][m].min() >= c.ESC_THROTTLE_CUTOFF,
             "esc_clipping": np.abs(log["cmd_thr"][m] - log["thr"][m]).max() <= 1e-3,
             "current": log["i"][m].max() <= c.OPT_CURRENT_FRAC * c.BATT_I_MAX}
    if tilt_check:
        tests["tilt_cmd"] = np.linalg.norm(log["tilt"], axis=1).max() <= c.TILT_ENV_FRAC * c.TILT_MAX
        tests["tilt"] = np.linalg.norm(log["x"][:, 3:5], axis=1).max() <= 0.96 * c.TILT_MAX
    return [k for k, ok in tests.items() if not ok]


def bisect(name, lo, hi, test):
    """Largest value in [lo, hi] that passes, with status for the report."""
    history = []

    def run(v):
        failed = test(v)
        history.append((float(v), failed))
        return failed

    info = dict(name=name, lo=lo, hi=hi, history=history)
    failed = run(lo)
    if failed:
        return lo, dict(info, status="INFEASIBLE at lower bound: " + ", ".join(failed))
    why = run(hi)
    if not why:
        return hi, dict(info, status="at upper bound")
    a, b = lo, hi
    for _ in range(10):
        mid = 0.5 * (a + b)
        failed = run(mid)
        if failed:
            b, why = mid, failed
        else:
            a = mid
    return a, dict(info, status="limited by " + ", ".join(why))


def outer_loop(c, g, attitude_bw):
    V, reports = c.PILOT_SPEED, []
    g = dict(g, KP_POS=0.0, KD_POS=1.0, YAW_RATE_MAX=np.radians(30), PILOT_CLIMB_SPEED=1.0)

    def kd_test(kd):
        log = manoeuvre(c, dict(g, KP_POS=0.0, KD_POS=kd), "speed", 0, 6.0)
        vx = log["x"][:, 6]
        return limits_ok(c, log) + (["speed_overshoot"] if vx.max() > 1.12 * V or vx.min() < -0.15 * V else [])

    hi = min(4.0, c.GRAVITY * c.TILT_MAX / max(V, 0.5) * 1.15)
    g["KD_POS"], r = bisect("KD_POS", 0.25, hi, kd_test)
    reports.append(r)
    by_damping, by_bandwidth = g["KD_POS"] ** 2 / (4 * c.ZETA_POS_MIN ** 2), (attitude_bw / 3.5) ** 2
    kp_hi = min(by_damping, by_bandwidth)

    def kp_test(kp):
        log = manoeuvre(c, dict(g, KP_POS=kp), "position", 0, 6.5)
        return limits_ok(c, log) + (["position_overshoot"] if log["x"][:, 0].max() > 1.08 * c.POS_STEP_M else [])

    lo = min(0.10, 0.5 * kp_hi)
    g["KP_POS"], r = bisect("KP_POS", lo, max(lo + 0.02, kp_hi), kp_test)
    if r["status"] == "at upper bound":
        r["status"] = "limited by " + ("damping ratio" if by_damping < by_bandwidth else "attitude bandwidth") + " constraint"
    reports.append(r)

    def climb_test(vz):
        log = manoeuvre(c, dict(g, KP_POS=0.0), "climb", vz, 5.0)
        reached = -log["x"][(log["t"] >= 2.0) & (log["t"] < 4.0), 8].min()
        return limits_ok(c, log, False, after=1.5) + (["climb_not_reached"] if reached < 0.85 * vz else [])

    g["PILOT_CLIMB_SPEED"], r = bisect("PILOT_CLIMB_SPEED", 0.15, 4.0, climb_test)
    reports.append(r)

    def yaw_test(rate):
        log = manoeuvre(c, dict(g, YAW_RATE_MAX=rate), "yaw", rate, 3.8)
        reached = log["x"][(log["t"] >= 0.6) & (log["t"] < 2.3), 11].max()
        return limits_ok(c, log, False) + (["yaw_rate_not_reached"] if reached < 0.85 * rate else [])

    g["YAW_RATE_MAX"], r = bisect("YAW_RATE_MAX", np.radians(3), np.radians(90), yaw_test)
    reports.append(r)
    return g, reports


def optimize(c, verbose=True):
    lin = linear_plant(c)
    results = {}
    for axis in AXES:
        for tier in TIERS:
            results[axis, tier] = optimize_axis(c, axis, tier, lin)
            if verbose:
                r = results[axis, tier]
                print(f"{axis:5s} {tier:7s} J={r['J']:.3f} hard={r['hard']:.3f} soft={r['soft']:.3f} at_bound={r['at_bound']}")
    anchors, outer = {}, {}
    for alpha, tier in zip((0.0, 0.5, 1.0), TIERS):
        g = {f"K_{a.upper()}": results[a, tier]["K"] for a in AXES}
        g["TAU_ACT"] = lin["tau"]
        bw = min(analyse(c, a, g[f"K_{a.upper()}"], lin)["bw"] for a in ("roll", "pitch"))
        g, outer[tier] = outer_loop(c, g, bw)
        anchors[str(alpha)] = {k: (np.asarray(v).tolist() if np.ndim(v) else float(v)) for k, v in g.items()}
        if verbose:
            for r in outer[tier]:
                print(f"{tier:7s} {r['name']:18s} {anchors[str(alpha)][r['name']]:.4f}  {r['status']}")
    return dict(hash=c.HASH, anchors=anchors), results, outer, lin


def write_report(c, folder, results, outer, gains):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    text = ["# Optimizer report", f"inputs hash {c.HASH}", "",
            "## Stage 1: constraints (value / limit, PASS or FAIL)"]
    for (axis, tier), r in results.items():
        text += [f"\n### {axis} {tier}",
                 f"start K {np.round(r['start_K'], 3).tolist()} (log10 q {np.round(r['start_log_q'], 2).tolist()})",
                 f"final K {np.round(r['K'], 3).tolist()} (log10 q {np.round(r['log_q'], 2).tolist()}), "
                 f"bounds {c.LOG_Q_BOUNDS}, at bound: {r['at_bound'] or 'none'}", "",
                 "| constraint | type | value | limit | result |", "|---|---|---|---|---|"]
        text += [f"| {n} | {'hard' if h else 'target'} | {v:.3f} | {lim:.3f} | {'PASS' if bad <= 1e-3 else 'FAIL'} |"
                 for n, v, lim, bad, h in r["rows"]]
    text += ["", "## Stage 2: outer loop", "| tier | variable | value | range | status |", "|---|---|---|---|---|"]
    for alpha, tier in zip(("0.0", "0.5", "1.0"), TIERS):
        text += [f"| {tier} | {r['name']} | {gains['anchors'][alpha][r['name']]:.4f} | {r['lo']:.3f} to {r['hi']:.3f} | {r['status']} |"
                 for r in outer[tier]]
    fig, axs = plt.subplots(4, 3, figsize=(13, 11))
    for i in range(4):
        for j, tier in enumerate(TIERS):
            r = outer[tier][i]
            for value, failed in r["history"]:
                axs[i, j].plot(r["history"].index((value, failed)), value, "rx" if failed else "go")
            axs[i, j].set(title=f"{tier} {r['name']}", xlabel="bisection trial")
    fig.suptitle("Stage 2: green passes all constraints, red fails")
    fig.tight_layout()
    fig.savefig(folder / "stage2_bisection.png", dpi=90)
    plt.close(fig)
    (folder / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    for key, label in ((1, "objective J"), (2, "hard violation"), (3, "soft violation")):
        fig, axs = plt.subplots(4, 3, figsize=(13, 11))
        for i, axis in enumerate(AXES):
            for j, tier in enumerate(TIERS):
                tr = np.array(results[axis, tier]["trace"])
                axs[i, j].plot(tr[:, key])
                for k in np.flatnonzero(np.diff(tr[:, 0])):
                    axs[i, j].axvline(k, color="gray", ls=":")
                axs[i, j].set(title=f"{axis} {tier}", xlabel="iteration", ylabel=label)
        fig.tight_layout()
        fig.savefig(folder / f"trace_{label.split()[0]}.png", dpi=90)
        plt.close(fig)
    # constraint chart: normalised margin, positive = satisfied
    fig, axs = plt.subplots(4, 1, figsize=(12, 14))
    for ax, axis in zip(axs, AXES):
        for j, tier in enumerate(TIERS):
            rows = results[axis, tier]["rows"]
            margin = [((v - lim) if ">=" in n else (lim - v)) / max(abs(lim), 1e-6) for n, v, lim, _, _ in rows]
            ax.bar(np.arange(len(rows)) + 0.27 * (j - 1), np.clip(margin, -1, 2), 0.27, label=tier)
        ax.set_xticks(range(len(rows)), [r[0] for r in rows], rotation=20, ha="right", fontsize=7)
        ax.axhline(0, color="k", lw=0.8)
        ax.set(title=f"{axis}: normalised constraint margin (below 0 = violated)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "constraints.png", dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("aircraft", nargs="?", default=str(config.DEFAULT_AIRCRAFT))
    args = ap.parse_args()
    c = config.load(args.aircraft)
    gains, results, outer, _ = optimize(c)
    out = config.ROOT / "gains" / f"{c.NAME}.json"
    out.write_text(json.dumps(gains, indent=2), encoding="utf-8")
    folder = config.ROOT / "results" / datetime.now().strftime("%Y%m%d_%H%M%S") / "optimizer"
    write_report(c, folder, results, outer, gains)
    print(f"gains  -> {out}\nreport -> {folder}")


if __name__ == "__main__":
    main()
