"""CONDUIT-aligned controller gain optimizer.

Run:  python -m solver.controller_optimize

Tasks:
  1. Hover linearization (motor lag tau, damping d, throttle sensitivity, yaw zero).
  2. Stage 1 (Inner loops: roll, pitch, yaw, alt) — LQR weights tuned against
     eigenvalues, disk margin, disturbance peak, damping, vibration, bandwidth,
     and phase delay; minimizes crossover wc + throttle noise + Ka.
  3. Stage 2 (Outer position loop: KP_POS, KD_POS) — (wn, zeta) tuned on the
     closed-inner plant using the same CONDUIT stability/margin/noise criteria
     with bandwidth separation (wc_outer <= wc_inner / 3).
  4. Stage 3 (Mission limits) — PILOT_CLIMB_SPEED from M1, YAW_RATE_MAX from M2.
  5. Reports & plots — gains/<name>.json + SHA-stamped optimizer plots.
"""
import argparse
import copy
import json
from datetime import datetime
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.optimize import minimize
from sim import config, missions, plant
from sim.controller import gains_at, mixer

AXES = ("roll", "pitch", "yaw", "alt")
TIERS = ("soft", "nominal", "crisp")
ALPHAS = (0.0, 0.5, 1.0)
W = np.logspace(-1.0, 2.75, 420)


# ---------------------------------------------------------------------------
# Task 1: Hover Linearization
# ---------------------------------------------------------------------------
def linear_plant(c):
    """Compute hover motor time constant, axis damping, mixer gain, and yaw zero."""
    w = missions.hover_omega(c)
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
        plus = np.array([c.MASS * c.GRAVITY, 0.0, 0.0, 0.0])
        minus = plus.copy()
        plus[i] += scale * du
        minus[i] -= scale * du
        return float(np.max(np.abs(mixer(c, plus, c.V_NOM) - mixer(c, minus, c.V_NOM))) / (2 * du))

    g_thr = {a: sensitivity(i, s) for a, i, s in zip(AXES, (1, 2, 3, 0), (c.IXX, c.IYY, c.IZZ, c.MASS))}
    zero = {a: 0.0 for a in AXES}
    if c.ROTOR_SPINUP_TORQUE and not c.YAW_ZERO_COMPENSATION:
        zero["yaw"] = float(np.mean(c.I_ROTOR / (2 * c.HOVER_B * w)))
    return dict(tau=tau, d=d, g_thr=g_thr, zero=zero)


# ---------------------------------------------------------------------------
# Task 2: Stage 1 — Inner-Loop LQR Synthesis & CONDUIT Frequency Analysis
# ---------------------------------------------------------------------------
def lqr(c, log_q, d, tau):
    """Solve continuous ARE for [K_pos, K_rate, K_act] on 3rd-order axis model."""
    A = np.array([[0, 1, 0], [0, -d, 1], [0, 0, -1 / tau]])
    B = np.array([[0], [0], [1 / tau]])
    q = np.clip(log_q, *c.LOG_Q_BOUNDS)
    P = solve_continuous_are(A, B, np.diag(10.0 ** q), np.eye(1))
    return (B.T @ P).ravel()


def crossing(y, target, direction):
    """First frequency in W where y crosses target going 'up' or 'down' (log-freq interp)."""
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


def _inner_t_cmd_poly(c, axis, K, lin):
    """Return Padé-based (num, den) polynomials of inner closed-loop T_cmd(s)."""
    d, tau, z = lin["d"][axis], lin["tau"], lin["zero"][axis]
    K1, K2, Ka = K
    D = c.CTRL_DELAY_S
    pade_num = [D * D / 12, -D / 2, 1.0]
    pade_den = [D * D / 12, D / 2, 1.0]
    num_ol = np.polymul(np.polymul([K2, K1], pade_num), [z, 1.0])
    den_ol = np.polymul(np.polymul([tau, 1.0 + Ka], [1.0, d, 0.0]), pade_den)
    return K1 * np.polymul(pade_num, [z, 1.0]), np.polyadd(den_ol, num_ol)


def analyse(c, axis, K, lin):
    """Compute CONDUIT frequency-domain metrics and closed-loop poles for one inner axis."""
    d, tau, z = lin["d"][axis], lin["tau"], lin["zero"][axis]
    K1, K2, Ka = K
    D, s = c.CTRL_DELAY_S, 1j * W
    _, char_poly = _inner_t_cmd_poly(c, axis, K, lin)
    poles = np.roots(char_poly)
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
        drb=crossing(np.abs(S), 1 / np.sqrt(2), "up"),
        bw=float(bw),
        tau_p=float(max(0.0, -(phase_2x + 180) * np.pi / 180 / max(2 * w180, 1e-6))),
        wc=crossing(np.abs(L), 1.0, "down"),
        Ka=float(Ka),
    )


def _spec_at_alpha(spec_dict, alpha):
    """Interpolate [soft, nominal, crisp] spec values at alpha in [0, 1]."""
    return {k: float(np.interp(alpha, ALPHAS, v)) for k, v in spec_dict.items()}


def constraints(c, axis, tier, m):
    """Return list of (name, value, limit, violation, is_hard) for inner axis."""
    idx = TIERS.index(tier) if isinstance(tier, str) else None
    sp = {k: v[idx] for k, v in c.AXIS_SPECS[axis].items()} if idx is not None else _spec_at_alpha(c.AXIS_SPECS[axis], tier)
    over = lambda v, lim: max(0.0, (v - lim) / abs(lim))
    under = lambda v, lim: max(0.0, (lim - v) / abs(lim))
    return [
        ("stability max Re <=", m["max_real"], -0.05, max(0.0, (m["max_real"] + 0.05) * 5), True),
        ("disk margin >=", m["disk_margin"], c.DISK_MARGIN_MIN, under(m["disk_margin"], c.DISK_MARGIN_MIN), True),
        ("disturbance peak dB <=", m["drp_db"], c.DRP_MAX_DB, over(m["drp_db"], c.DRP_MAX_DB), True),
        ("min damping >=", m["zeta_min"], c.ZETA_MIN, under(m["zeta_min"], c.ZETA_MIN), True),
        ("effective damping <=", m["zeta_eff"], c.ZETA_EFF_MAX, over(m["zeta_eff"], c.ZETA_EFF_MAX), True),
        ("vibration gain dB <=", m["T_vib_db"], sp["T_vib_max"], over(m["T_vib_db"], sp["T_vib_max"]), True),
        ("throttle noise <=", m["throttle_noise"], sp["vib_thr_max"], over(m["throttle_noise"], sp["vib_thr_max"]), True),
        ("rejection bandwidth >=", m["drb"], sp["drb_min"], under(m["drb"], sp["drb_min"]), False),
        ("command bandwidth >=", m["bw"], sp["bw_min"], under(m["bw"], sp["bw_min"]), False),
        ("phase delay s <=", m["tau_p"], sp["tau_p_max"], over(m["tau_p"], sp["tau_p_max"]), False),
    ]


def inner_objective(c, axis, tier, m):
    """CONDUIT inner objective: crossover wc + actuator throttle noise + Ka."""
    idx = TIERS.index(tier) if isinstance(tier, str) else None
    sp = {k: v[idx] for k, v in c.AXIS_SPECS[axis].items()} if idx is not None else _spec_at_alpha(c.AXIS_SPECS[axis], tier)
    return 0.5 * m["wc"] / sp["wc_ref"] + 0.35 * m["throttle_noise"] / sp["vib_thr_max"] + 0.15 * m["Ka"] / 1.5


def optimize_axis(c, axis, tier, lin):
    """Optimize 3 LQR weights for one inner axis and tier (or numeric alpha)."""
    trace = []

def _inner_problem(c, axis, tier, lin):
    """Build evaluator, grid start, and 3 Nelder-Mead phase specs for one inner axis."""
    def evaluate(x):
        K = lqr(c, x, lin["d"][axis], lin["tau"])
        m = analyse(c, axis, K, lin)
        rows = constraints(c, axis, tier, m)
        hard = max(r[3] for r in rows if r[4])
        soft = max(r[3] for r in rows if not r[4])
        J = inner_objective(c, axis, tier, m)
        return hard, soft, J, K, m, rows

    grid = [np.array([a, b, g]) for a in np.linspace(0, 4, 5)
            for b in np.linspace(-1.5, 2, 5) for g in np.linspace(-2.5, 0.5, 4)]
    start = min(grid, key=lambda y: 1e3 * evaluate(y)[0] + 50 * evaluate(y)[1] + evaluate(y)[2])
    phases = [
        (lambda h, s, J: h * h + 1e-3 * s + 1e-5 * J, 60, 1e-5),
        (lambda h, s, J: s + 500 * h * h + 50 * h + 1e-3 * J, 100, 1e-4),
        (lambda h, s, J: J + 2000 * h * h + 100 * h + 500 * s * s + 40 * s, 140, 1e-4),
    ]
    return evaluate, start, phases


def _run_inner_phase(c, evaluate, x, trace, phase_idx, phase_spec):
    """Run one Nelder-Mead phase (0=hard, 1=soft, 2=objective) and return updated x."""
    cost, iterations, tol = phase_spec
    if phase_idx == 0 and evaluate(x)[0] <= 1e-6:
        return x

    def record(y):
        h, s, J = evaluate(y)[:3]
        trace.append((phase_idx + 1, J, h, s))

    return minimize(
        lambda y: cost(*evaluate(y)[:3]), x, method="Nelder-Mead",
        bounds=[c.LOG_Q_BOUNDS] * 3, callback=record,
        options=dict(maxiter=iterations, xatol=5e-3, fatol=tol),
    ).x


def _finish_inner(c, evaluate, start, x, trace):
    """Package Stage 1 result dictionary for one (axis, tier)."""
    hard, soft, J, K, m, rows = evaluate(x)
    lo, hi = c.LOG_Q_BOUNDS
    at_bound = [n for n, v in zip(("q_pos", "q_rate", "q_act"), x) if v - lo < 0.02 or hi - v < 0.02]
    return dict(K=K, log_q=x, start_K=evaluate(start)[3], start_log_q=start, J=J, trace=trace,
                rows=rows, at_bound=at_bound, hard=hard, soft=soft, metrics=m)


def optimize_axis(c, axis, tier, lin):
    """Optimize 3 LQR weights for one inner axis and tier (or numeric alpha)."""
    evaluate, start, phases = _inner_problem(c, axis, tier, lin)
    x, trace = start, []
    for i, spec in enumerate(phases):
        x = _run_inner_phase(c, evaluate, x, trace, i, spec)
    return _finish_inner(c, evaluate, start, x, trace)


# ---------------------------------------------------------------------------
# Task 3: Stage 2 — Outer-Loop CONDUIT Optimization (Closed Inner Loop)
# ---------------------------------------------------------------------------
def analyse_outer(c, kp, kd, K_roll, K_pitch, lin):
    """Evaluate CONDUIT metrics for outer position loop with closed inner roll & pitch."""
    s = 1j * W
    D, tau = c.CTRL_DELAY_S, lin["tau"]
    worst = None
    all_metrics = []

    for axis, K in (("roll", K_roll), ("pitch", K_pitch)):
        d, z = lin["d"][axis], lin["zero"][axis]
        K1, K2, Ka = K
        num_in, den_in = _inner_t_cmd_poly(c, axis, K, lin)
        char_out = np.polyadd(np.polymul([1.0, 0.0, 0.0], den_in), np.polymul([kd, kp], num_in))
        poles = np.roots(char_out)
        max_real = float(poles.real.max())
        osc = poles[np.abs(poles.imag) > 1e-5]

        lead = (tau * s + 1) / (tau * s + 1 + Ka)
        G_in = np.exp(-D * s) * (1 + z * s) / ((tau * s + 1) * s * (s + d))
        L_in = lead * (K1 + K2 * s) * G_in
        T_in = K1 * lead * G_in / (1 + L_in)

        L = (kp + kd * s) * T_in / (s ** 2)
        S = 1.0 / (1.0 + L)
        T, T_cmd = L * S, kp * T_in / (s ** 2) * S

        phase = np.degrees(np.unwrap(np.angle(T_cmd)))
        mag = 20 * np.log10(np.maximum(np.abs(T_cmd), 1e-12))
        w180 = crossing(phase, -180, "down")
        gain_180 = np.interp(np.log(w180), np.log(W), mag)
        bw = min(crossing(phase, -135, "down"), crossing(mag, gain_180 + 6, "down"), crossing(mag, -3, "down"))
        phase_2x = np.interp(np.log(min(2 * w180, W[-1])), np.log(W), phase)

        m_in = analyse(c, axis, K, lin)
        high = (W >= 2 * m_in["wc"]) & (W <= 2 * np.pi * c.VIB_FREQ_HZ)
        if not np.any(high):
            high = W >= 2 * m_in["wc"]
        # Inner-loop tilt-cmd sensitivity to 1 cm high-freq position sensor noise
        theta_noise = float(np.max(np.abs((kp + kd * s[high]) / c.GRAVITY * S[high])) * 0.01)

        all_metrics.append(dict(
            max_real=max_real,
            disk_margin=float(1 / max(np.max(np.abs(S - 0.5)), 1e-9)) if max_real < -0.02 else 0.0,
            drp_db=float(20 * np.log10(max(np.max(np.abs(S)), 1e-9))),
            zeta_min=float(np.min(-osc.real / np.abs(osc))) if len(osc) else 1.0,
            drb=crossing(np.abs(S), 1 / np.sqrt(2), "up"),
            bw=float(bw),
            tau_p=float(max(0.0, -(phase_2x + 180) * np.pi / 180 / max(2 * w180, 1e-6))),
            wc=crossing(np.abs(L), 1.0, "down"),
            wc_inner=m_in["wc"],
            bw_inner=m_in["bw"],
            theta_noise=theta_noise,
        ))

    worst = dict(
        max_real=max(m["max_real"] for m in all_metrics),
        disk_margin=min(m["disk_margin"] for m in all_metrics),
        drp_db=max(m["drp_db"] for m in all_metrics),
        zeta_min=min(m["zeta_min"] for m in all_metrics),
        drb=min(m["drb"] for m in all_metrics),
        bw=min(m["bw"] for m in all_metrics),
        tau_p=max(m["tau_p"] for m in all_metrics),
        wc=max(m["wc"] for m in all_metrics),
        wc_inner=min(m["wc_inner"] for m in all_metrics),
        bw_inner=min(m["bw_inner"] for m in all_metrics),
        theta_noise=max(m["theta_noise"] for m in all_metrics),
    )
    return worst


def constraints_outer(c, tier, m):
    """CONDUIT constraints for outer loop aligned with Stage 1."""
    idx = TIERS.index(tier)
    wc_sep = m["wc_inner"] / 3.0
    theta_lim = 0.5 * c.TILT_MAX                            # max inner-loop tilt-cmd noise (~0.218 rad)
    drb_min = [0.35, 0.45, 0.55][idx]
    bw_min = [0.50, 0.65, 0.80][idx]
    tau_p_max = [0.45, 0.40, 0.35][idx]
    over = lambda v, lim: max(0.0, (v - lim) / abs(lim))
    under = lambda v, lim: max(0.0, (lim - v) / abs(lim))
    return [
        ("stability max Re <=", m["max_real"], -0.05, max(0.0, (m["max_real"] + 0.05) * 5), True),
        ("disk margin >=", m["disk_margin"], c.DISK_MARGIN_MIN, under(m["disk_margin"], c.DISK_MARGIN_MIN), True),
        ("disturbance peak dB <=", m["drp_db"], c.DRP_MAX_DB, over(m["drp_db"], c.DRP_MAX_DB), True),
        ("min damping >=", m["zeta_min"], c.ZETA_MIN, under(m["zeta_min"], c.ZETA_MIN), True),
        ("crossover sep <= wc_in/3", m["wc"], wc_sep, over(m["wc"], wc_sep), True),
        ("inner cmd noise rad <=", m["theta_noise"], theta_lim, over(m["theta_noise"], theta_lim), True),
        ("rejection bandwidth >=", m["drb"], drb_min, under(m["drb"], drb_min), False),
        ("command bandwidth >=", m["bw"], bw_min, under(m["bw"], bw_min), False),
        ("phase delay s <=", m["tau_p"], tau_p_max, over(m["tau_p"], tau_p_max), False),
    ]


def optimize_outer_conduit(c, tier, K_roll, K_pitch, lin):
    """Optimize outer (wn, zeta) -> (KP_POS, KD_POS) under CONDUIT criteria."""
    m_ref = analyse_outer(c, 0.25, 0.9, K_roll, K_pitch, lin)
    wc_inner = m_ref["wc_inner"]
    wc_ref = wc_inner / 4.5
    trace = []

    def evaluate(vec):
        wn, zeta = float(vec[0]), float(vec[1])
        kp, kd = wn * wn, 2.0 * zeta * wn
        m = analyse_outer(c, kp, kd, K_roll, K_pitch, lin)
        rows = constraints_outer(c, tier, m)
        hard = max(r[3] for r in rows if r[4])
        soft = max(r[3] for r in rows if not r[4])
        J = 0.60 * (m["wc"] / wc_ref) + 0.40 * (m["theta_noise"] / (0.5 * c.TILT_MAX))
        return hard, soft, J, kp, kd, m, rows

    bounds = [(0.20, wc_inner / 3.0), (0.70, 1.0)]
    grid = [np.array([wn, z]) for wn in np.linspace(0.30, min(1.5, wc_inner / 3.5), 10)
            for z in np.linspace(0.72, 0.98, 6)]
    x = min(grid, key=lambda v: 1e3 * evaluate(v)[0] + 50 * evaluate(v)[1] + evaluate(v)[2])

    phases = [
        (lambda h, s, J: h * h + 1e-3 * s + 1e-5 * J, 50, 1e-5),
        (lambda h, s, J: s + 500 * h * h + 50 * h + 1e-3 * J, 80, 1e-4),
        (lambda h, s, J: J + 2000 * h * h + 100 * h + 500 * s * s + 40 * s, 100, 1e-4),
    ]
    for i, (cost, iters, tol) in enumerate(phases):
        def record(y, phase=i + 1):
            h, s, J = evaluate(y)[:3]
            trace.append((phase, J, h, s))

        if i == 0 and evaluate(x)[0] <= 1e-6:
            continue
        x = minimize(lambda y: cost(*evaluate(y)[:3]), x, method="Nelder-Mead",
                     bounds=bounds, callback=record,
                     options=dict(maxiter=iters, xatol=1e-3, fatol=tol)).x

    hard, soft, J, kp, kd, m, rows = evaluate(x)
    return dict(wn=float(x[0]), zeta=float(x[1]), KP_POS=float(kp), KD_POS=float(kd),
                J=float(J), hard=float(hard), soft=float(soft), rows=rows, metrics=m, trace=trace)


# ---------------------------------------------------------------------------
# Task 4: Stage 3 — Mission-Derived Climb Speed (M1) & Max Yaw Rate (M2)
# ---------------------------------------------------------------------------
def _bisect(name, lo, hi, test):
    history = []

    def check_val(v):
        failed = test(v)
        history.append((float(v), failed))
        return failed

    info = dict(name=name, lo=lo, hi=hi, history=history)
    if check_val(lo):
        return lo, dict(info, status="INFEASIBLE at lower bound: " + ", ".join(history[-1][1]))
    why = check_val(hi)
    if not why:
        return hi, dict(info, status="at upper bound")
    a, b = lo, hi
    for _ in range(10):
        mid = 0.5 * (a + b)
        failed = check_val(mid)
        if failed:
            b, why = mid, failed
        else:
            a = mid
    return a, dict(info, status="limited by " + ", ".join(why))


def mission_limits(c, g):
    """Derive PILOT_CLIMB_SPEED from M1 and bisect YAW_RATE_MAX on M2."""
    c_opt = copy.copy(c)
    c_opt.V_AUTOLAND = 0.0                                  # Disable autoland during tuning

    # 1. Measure climb speed from M1
    log_m1 = missions.run(c_opt, g, "M1", intensity_pct=0.0)
    climb_speed = float(max(0.5, np.abs(log_m1["x"][:, 8]).max()))

    # 2. Bisect YAW_RATE_MAX directly on M2
    def yaw_test(rate):
        log = missions.run(c_opt, dict(g, YAW_RATE_MAX=rate), "M2", intensity_pct=0.0)
        failed = [k for k, ok in missions.check(c_opt, "M2", log).items() if not ok]
        if log["throttle"].max() > c.OPT_THR_MAX:
            failed.append("throttle_max")
        if log["throttle"].min() < c.OPT_THR_MIN:
            failed.append("throttle_min")
        if log["i_batt"].max() > c.OPT_CURRENT_FRAC * c.BATT_I_MAX:
            failed.append("current")
        return failed

    yaw_rate, yaw_report = _bisect("YAW_RATE_MAX", np.radians(20.0), np.radians(90.0), yaw_test)
    return climb_speed, yaw_rate, yaw_report


# ---------------------------------------------------------------------------
# Task 5: Full Optimization Pipeline, Report & SHA-Stamped Plots
# ---------------------------------------------------------------------------
def optimize(c, verbose=True, progress=None):
    """Run Stage 1 (inner LQR), Stage 2 (outer CONDUIT), and Stage 3 (M1/M2 limits)."""
    def report(stage, frac):
        if progress is not None:
            progress(stage, float(frac))

    lin = linear_plant(c)
    pairs = [(axis, tier) for axis in AXES for tier in TIERS]
    state = {}
    for idx, (axis, tier) in enumerate(pairs):
        report("hard", 0.12 * idx / len(pairs))
        evaluate, start, phases = _inner_problem(c, axis, tier, lin)
        state[axis, tier] = [evaluate, start, phases, start, []]

    for phase_idx, stage, base_f, span_f in (
        (0, "hard", 0.12, 0.13),
        (1, "soft", 0.25, 0.25),
        (2, "objective", 0.50, 0.12),
    ):
        for idx, key in enumerate(pairs):
            report(stage, base_f + span_f * idx / len(pairs))
            ev, start, phases, x, trace = state[key]
            state[key][3] = _run_inner_phase(c, ev, x, trace, phase_idx, phases[phase_idx])

    results = {}
    for axis, tier in pairs:
        ev, start, _, x, trace = state[axis, tier]
        r = results[axis, tier] = _finish_inner(c, ev, start, x, trace)
        if verbose:
            print(f"{axis:5s} {tier:7s} J={r['J']:.3f} hard={r['hard']:.3f} soft={r['soft']:.3f} at_bound={r['at_bound']}")

    anchors, outer_res, yaw_reports = {}, {}, {}
    for idx, (alpha, tier) in enumerate(zip(ALPHAS, TIERS)):
        report("objective", 0.62 + 0.13 * idx / len(TIERS))
        g = {f"K_{a.upper()}": results[a, tier]["K"] for a in AXES}
        g["TAU_ACT"] = lin["tau"]
        out = optimize_outer_conduit(c, tier, g["K_ROLL"], g["K_PITCH"], lin)
        outer_res[tier] = out
        g["KP_POS"], g["KD_POS"] = out["KP_POS"], out["KD_POS"]
        g["YAW_RATE_MAX"] = np.radians(30.0)
        g["PILOT_CLIMB_SPEED"], g["YAW_RATE_MAX"], yaw_reports[tier] = mission_limits(c, g)
        anchors[str(alpha)] = {k: (np.asarray(v).tolist() if np.ndim(v) else float(v)) for k, v in g.items()}
        if verbose:
            print(f"{tier:7s} KP_POS={out['KP_POS']:.4f} KD_POS={out['KD_POS']:.4f} "
                  f"wc_out={out['metrics']['wc']:.2f} dm={out['metrics']['disk_margin']:.2f} "
                  f"CLIMB={g['PILOT_CLIMB_SPEED']:.2f} YAW_RATE={np.degrees(g['YAW_RATE_MAX']):.1f}deg/s ({yaw_reports[tier]['status']})")

    report("objective", 0.75)
    return dict(hash=c.HASH, anchors=anchors), results, outer_res, yaw_reports, lin


def _plot_kp_kd_constraints(c, folder, results, outer_res, gains, lin):
    """Plot Kp vs Kd constraint boundaries, feasible region, and optimal alpha sweep per axis."""
    import matplotlib.pyplot as plt

    alphas_fine = np.linspace(0.0, 1.0, 11)
    fig, axs = plt.subplots(2, 3, figsize=(16, 10))
    panels = list(AXES) + ["outer_pos"]

    for ax, panel in zip(axs.ravel(), panels):
        if panel != "outer_pos":
            k_pts = np.array([gains_at(gains, a)[f"K_{panel.upper()}"] for a in alphas_fine])
            k1_min, k1_max = max(0.05, 0.25 * k_pts[:, 0].min()), 2.2 * k_pts[:, 0].max()
            k2_min, k2_max = max(0.05, 0.25 * k_pts[:, 1].min()), 2.2 * k_pts[:, 1].max()
            K1g, K2g = np.meshgrid(np.linspace(k1_min, k1_max, 24), np.linspace(k2_min, k2_max, 24))
            ka_max = max(0.8, 3.0 * float(k_pts[:, 2].max()))
            ka_grid = np.unique(np.r_[np.linspace(0.0, ka_max, 15), k_pts[:, 2]])

            keys = ("dm", "drp", "zmin", "zeff", "tvib", "noise", "drb", "bw", "mreal")
            Z = {k: np.zeros_like(K1g) for k in keys}
            sp_nom = {k: v[1] for k, v in c.AXIS_SPECS[panel].items()}
            for i in range(K1g.shape[0]):
                for j in range(K1g.shape[1]):
                    best_score, m = None, None
                    for ka in ka_grid:
                        cand = analyse(c, panel, [K1g[i, j], K2g[i, j], float(ka)], lin)
                        hard = max(r[3] for r in constraints(c, panel, "nominal", cand) if r[4])
                        score = (hard, inner_objective(c, panel, "nominal", cand))
                        if best_score is None or score < best_score:
                            best_score, m = score, cand
                    Z["dm"][i, j] = m["disk_margin"]
                    Z["drp"][i, j] = m["drp_db"]
                    Z["zmin"][i, j] = m["zeta_min"]
                    Z["zeff"][i, j] = m["zeta_eff"]
                    Z["tvib"][i, j] = m["T_vib_db"]
                    Z["noise"][i, j] = m["throttle_noise"]
                    Z["drb"][i, j] = m["drb"]
                    Z["bw"][i, j] = m["bw"]
                    Z["mreal"][i, j] = m["max_real"]

            feas = (
                (Z["mreal"] <= -0.05)
                & (Z["dm"] >= c.DISK_MARGIN_MIN) & (Z["drp"] <= c.DRP_MAX_DB)
                & (Z["zmin"] >= c.ZETA_MIN) & (Z["zeff"] <= c.ZETA_EFF_MAX)
                & (Z["tvib"] <= sp_nom["T_vib_max"]) & (Z["noise"] <= sp_nom["vib_thr_max"])
            )
            ax.contourf(K1g, K2g, feas.astype(float), levels=[0.5, 1.5], colors=["#9be39b"], alpha=0.85)
            specs = [
                ("dm", c.DISK_MARGIN_MIN, "b", "-", f"DM={c.DISK_MARGIN_MIN}"),
                ("drp", c.DRP_MAX_DB, "r", "-", f"DRP={c.DRP_MAX_DB}dB"),
                ("zmin", c.ZETA_MIN, "m", "-", f"zeta_min={c.ZETA_MIN}"),
                ("zeff", c.ZETA_EFF_MAX, "c", "--", f"zeta_eff={c.ZETA_EFF_MAX}"),
                ("noise", sp_nom["vib_thr_max"], "orange", "-", "thr_noise"),
                ("drb", sp_nom["drb_min"], "g", ":", "DRB(nom)"),
                ("bw", sp_nom["bw_min"], "k", ":", "BW(nom)"),
            ]
            for key, lvl, col, ls, lbl in specs:
                if Z[key].min() < lvl < Z[key].max():
                    cs = ax.contour(K1g, K2g, Z[key], levels=[lvl], colors=[col], linestyles=[ls], linewidths=1.3)
                    cs.collections[0].set_label(lbl) if hasattr(cs, "collections") else ax.plot([], [], color=col, ls=ls, label=lbl)

            ax.plot(k_pts[:, 0], k_pts[:, 1], "k.-", lw=2, label="alpha sweep")
            for a, tier, mk in zip(ALPHAS, TIERS, ("o", "s", "^")):
                pt = gains_at(gains, a)[f"K_{panel.upper()}"]
                ax.plot(pt[0], pt[1], marker=mk, ms=8, label=f"{tier} (a={a})")
            ax.set(title=f"{panel} (best Ka in [0, {ka_max:.2f}])", xlabel="Kp (K1)", ylabel="Kd (K2)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6.5, loc="best")
        else:
            kp_pts = np.array([gains_at(gains, a)["KP_POS"] for a in alphas_fine])
            kd_pts = np.array([gains_at(gains, a)["KD_POS"] for a in alphas_fine])
            k_roll = gains_at(gains, 0.5)["K_ROLL"]
            k_pitch = gains_at(gains, 0.5)["K_PITCH"]
            kp_min, kp_max = max(0.05, 0.3 * kp_pts.min()), max(1.2, 1.8 * kp_pts.max())
            kd_min, kd_max = max(0.2, 0.4 * kd_pts.min()), max(2.2, 1.8 * kd_pts.max())
            KPg, KDg = np.meshgrid(np.linspace(kp_min, kp_max, 28), np.linspace(kd_min, kd_max, 28))

            Z = {k: np.zeros_like(KPg) for k in ("dm", "drp", "zmin", "wc", "noise", "drb", "bw")}
            wc_lim = outer_res["nominal"]["metrics"]["wc_inner"] / 3.0
            for i in range(KPg.shape[0]):
                for j in range(KPg.shape[1]):
                    m = analyse_outer(c, KPg[i, j], KDg[i, j], k_roll, k_pitch, lin)
                    Z["dm"][i, j] = m["disk_margin"]
                    Z["drp"][i, j] = m["drp_db"]
                    Z["zmin"][i, j] = m["zeta_min"]
                    Z["wc"][i, j] = m["wc"]
                    Z["noise"][i, j] = m["theta_noise"]
                    Z["drb"][i, j] = m["drb"]
                    Z["bw"][i, j] = m["bw"]

            feas = (
                (Z["dm"] >= c.DISK_MARGIN_MIN) & (Z["drp"] <= c.DRP_MAX_DB)
                & (Z["zmin"] >= c.ZETA_MIN) & (Z["wc"] <= wc_lim) & (Z["noise"] <= 0.5 * c.TILT_MAX)
            )
            ax.contourf(KPg, KDg, feas.astype(float), levels=[0.5, 1.5], colors=["#9be39b"], alpha=0.85)
            for key, lvl, col, ls, lbl in (
                ("dm", c.DISK_MARGIN_MIN, "b", "-", f"DM={c.DISK_MARGIN_MIN}"),
                ("drp", c.DRP_MAX_DB, "r", "-", f"DRP={c.DRP_MAX_DB}dB"),
                ("zmin", c.ZETA_MIN, "m", "-", f"zeta_min={c.ZETA_MIN}"),
                ("wc", wc_lim, "brown", "--", f"wc<=wc_in/3 ({wc_lim:.2f})"),
                ("noise", 0.5 * c.TILT_MAX, "orange", "-", f"theta_noise<={0.5 * c.TILT_MAX:.2f}"),
                ("drb", 0.45, "g", ":", "DRB(nom)=0.45"),
                ("bw", 0.65, "k", ":", "BW(nom)=0.65"),
            ):
                if Z[key].min() < lvl < Z[key].max():
                    ax.contour(KPg, KDg, Z[key], levels=[lvl], colors=[col], linestyles=[ls], linewidths=1.3)
                    ax.plot([], [], color=col, ls=ls, label=lbl)

            ax.plot(kp_pts, kd_pts, "k.-", lw=2, label="alpha sweep")
            for a, tier, mk in zip(ALPHAS, TIERS, ("o", "s", "^")):
                pt = gains_at(gains, a)
                ax.plot(pt["KP_POS"], pt["KD_POS"], marker=mk, ms=8, label=f"{tier} (a={a})")
            ax.set(title="outer position (closed inner nominal)", xlabel="KP_POS", ylabel="KD_POS")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6.5, loc="best")

    axs.ravel()[-1].axis("off")
    fig.suptitle(f"Kp vs Kd Constraints & Alpha Sweep [hash {c.HASH}]")
    fig.tight_layout()
    fig.savefig(folder / "kp_kd_constraints.png", dpi=100)
    plt.close(fig)


def _plot_inner_objective_vs_alpha(c, folder, gains, lin):
    """Plot all feasible candidate J(alpha) solutions vs Pareto front (direct optimal & gains_at)."""
    import matplotlib.pyplot as plt

    alphas_eval = np.linspace(0.0, 1.0, 11)
    alphas_opt = np.linspace(0.0, 1.0, 5)
    grid_q = [np.array([a, b, g]) for a in np.linspace(0.0, 3.5, 6)
              for b in np.linspace(-1.5, 2.0, 6) for g in np.linspace(-2.5, 0.5, 4)]
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    for ax, axis in zip(axs.ravel(), AXES):
        # Precompute metrics for all grid candidates once per axis
        grid_m = [analyse(c, axis, lqr(c, q, lin["d"][axis], lin["tau"]), lin) for q in grid_q]
        cloud_a, cloud_j = [], []
        j_opt = []
        for a in alphas_opt:
            r = optimize_axis(c, axis, float(a), lin)
            j_opt.append(r["J"])
            for m in grid_m:
                rows = constraints(c, axis, float(a), m)
                if max(row[3] for row in rows if row[4]) <= 1e-3:
                    cloud_a.append(float(a))
                    cloud_j.append(inner_objective(c, axis, float(a), m))

        j_interp = []
        for a in alphas_eval:
            K = gains_at(gains, float(a))[f"K_{axis.upper()}"]
            m = analyse(c, axis, K, lin)
            j_interp.append(inner_objective(c, axis, float(a), m))

        if cloud_a:
            ax.scatter(cloud_a, cloud_j, c="0.6", s=14, alpha=0.45, label="feasible candidates")
        ax.plot(alphas_eval, j_interp, "b-", lw=2, label="gains_at(alpha) sweep")
        ax.plot(alphas_opt, j_opt, "ro--", ms=6, label="Pareto optimal J(alpha)")
        for a in ALPHAS:
            K = gains_at(gains, a)[f"K_{axis.upper()}"]
            j_anc = inner_objective(c, axis, a, analyse(c, axis, K, lin))
            ax.plot(a, j_anc, "gs", ms=8, label="anchor" if a == 0.0 else None)
        ax.set(title=f"{axis}: objective J vs alpha (Pareto front)",
               xlabel="alpha (0=soft, 0.5=nominal, 1=crisp)", ylabel="Objective J")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(f"Inner-Loop Objective vs Alpha [hash {c.HASH}]")
    fig.tight_layout()
    fig.savefig(folder / "inner_objective_vs_alpha.png", dpi=100)
    plt.close(fig)


def write_report(c, folder, results, outer_res, yaw_reports, gains, lin, progress=None):
    """Write markdown summary report and all SHA-stamped optimizer diagnostic plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def report(frac):
        if progress is not None:
            progress("plot making", float(frac))

    report(0.76)
    folder.mkdir(parents=True, exist_ok=True)
    text = [
        "# Optimizer Report",
        f"inputs hash: `{c.HASH}`",
        "",
        "## Stage 1: Inner-Loop Constraints (value / limit)",
    ]
    for (axis, tier), r in results.items():
        text += [
            f"\n### {axis} ({tier})",
            f"final K = {np.round(r['K'], 3).tolist()} (log10 q = {np.round(r['log_q'], 2).tolist()}), "
            f"at bound: {r['at_bound'] or 'none'}",
            "",
            "| constraint | type | value | limit | result |",
            "|---|---|---|---|---|",
        ]
        text += [
            f"| {n} | {'hard' if h else 'target'} | {v:.3f} | {lim:.3f} | {'PASS' if bad <= 1e-3 else 'FAIL'} |"
            for n, v, lim, bad, h in r["rows"]
        ]

    text += ["", "## Stage 2: Outer-Loop CONDUIT (KP_POS, KD_POS)", "| tier | wn | zeta | KP_POS | KD_POS | wc_out | DM | DRP (dB) | hard | soft |", "|---|---|---|---|---|---|---|---|---|---|"]
    for tier in TIERS:
        o = outer_res[tier]
        m = o["metrics"]
        text.append(f"| {tier} | {o['wn']:.3f} | {o['zeta']:.3f} | {o['KP_POS']:.4f} | {o['KD_POS']:.4f} | {m['wc']:.2f} | {m['disk_margin']:.2f} | {m['drp_db']:.2f} | {o['hard']:.3f} | {o['soft']:.3f} |")

    text += ["", "## Stage 3: Mission Limits (M1 climb, M2 yaw bisection)", "| tier | PILOT_CLIMB_SPEED (m/s) | YAW_RATE_MAX (deg/s) | M2 status |", "|---|---|---|---|"]
    for alpha, tier in zip(("0.0", "0.5", "1.0"), TIERS):
        g = gains["anchors"][alpha]
        text.append(f"| {tier} | {g['PILOT_CLIMB_SPEED']:.3f} | {np.degrees(g['YAW_RATE_MAX']):.1f} | {yaw_reports[tier]['status']} |")
    (folder / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    # 1. Stage 1 Nelder-Mead traces
    for idx_k, (key, label) in enumerate(((1, "objective J"), (2, "hard violation"), (3, "soft violation"))):
        fig, axs = plt.subplots(4, 3, figsize=(13, 11))
        for i, axis in enumerate(AXES):
            for j, tier in enumerate(TIERS):
                tr = np.array(results[axis, tier]["trace"])
                if len(tr):
                    axs[i, j].plot(tr[:, key])
                    for k in np.flatnonzero(np.diff(tr[:, 0])):
                        axs[i, j].axvline(k, color="gray", ls=":")
                axs[i, j].set(title=f"{axis} {tier}", xlabel="iteration", ylabel=label)
                axs[i, j].grid(True, alpha=0.3)
        fig.suptitle(f"Stage 1 Inner-Loop Trace ({label}) [hash {c.HASH}]")
        fig.tight_layout()
        fig.savefig(folder / f"trace_{label.split()[0]}.png", dpi=90)
        plt.close(fig)
        report(0.78 + 0.04 * (idx_k + 1))

    # 2. Stage 2 outer CONDUIT trace + Stage 3 M2 yaw bisection
    fig, axs = plt.subplots(2, 3, figsize=(13, 7))
    for j, tier in enumerate(TIERS):
        tr = np.array(outer_res[tier]["trace"])
        if len(tr):
            axs[0, j].plot(tr[:, 1], label="J_out")
            axs[0, j].plot(tr[:, 2], label="hard")
        axs[0, j].set(title=f"outer CONDUIT ({tier})", xlabel="iteration")
        axs[0, j].grid(True, alpha=0.3)
        axs[0, j].legend(fontsize=7)
        r = yaw_reports[tier]
        for idx_t, (val, failed) in enumerate(r["history"]):
            axs[1, j].plot(idx_t, np.degrees(val), "rx" if failed else "go")
        axs[1, j].set(title=f"M2 YAW_RATE_MAX ({tier})", xlabel="bisection trial", ylabel="deg/s")
        axs[1, j].grid(True, alpha=0.3)
    fig.suptitle(f"Stage 2 Outer CONDUIT & Stage 3 M2 Yaw Bisection [hash {c.HASH}]")
    fig.tight_layout()
    fig.savefig(folder / "stage2_bisection.png", dpi=90)
    plt.close(fig)
    report(0.92)

    # 4. New CONDUIT plots: Kp vs Kd constraints & Inner Objective vs Alpha
    _plot_kp_kd_constraints(c, folder, results, outer_res, gains, lin)
    report(0.96)
    _plot_inner_objective_vs_alpha(c, folder, gains, lin)
    report(1.00)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("aircraft", nargs="?", default=str(config.DEFAULT_AIRCRAFT))
    args = ap.parse_args()
    c = config.load(args.aircraft)
    gains, results, outer_res, yaw_reports, lin = optimize(c)
    out = config.ROOT / "gains" / f"{c.NAME}.json"
    out.write_text(json.dumps(gains, indent=2), encoding="utf-8")
    folder = config.ROOT / "results" / datetime.now().strftime("%Y%m%d_%H%M%S") / "optimizer"
    write_report(c, folder, results, outer_res, yaw_reports, gains, lin)
    print(f"gains  -> {out}\nreport -> {folder}")


if __name__ == "__main__":
    main()
