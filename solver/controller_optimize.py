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
from sim.controller import Controller, extract_model, gains_at, mixer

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


def _freq_metrics(L, T_cmd, char_poly):
    """Extract common CONDUIT frequency-domain & pole metrics from (L, T_cmd, char_poly)."""
    poles = np.roots(char_poly)
    max_real = float(poles.real.max())
    osc = poles[np.abs(poles.imag) > 1e-5]
    S = 1.0 / (1.0 + L)

    phase = np.degrees(np.unwrap(np.angle(T_cmd)))
    mag = 20 * np.log10(np.maximum(np.abs(T_cmd), 1e-12))
    w180 = crossing(phase, -180, "down")
    gain_180 = np.interp(np.log(w180), np.log(W), mag)
    bw = min(crossing(phase, -135, "down"), crossing(mag, gain_180 + 6, "down"), crossing(mag, -3, "down"))
    phase_2x = np.interp(np.log(min(2 * w180, W[-1])), np.log(W), phase)
    return dict(
        S=S,
        max_real=max_real,
        disk_margin=float(1 / max(np.max(np.abs(S - 0.5)), 1e-9)) if max_real < -0.02 else 0.0,
        drp_db=float(20 * np.log10(max(np.max(np.abs(S)), 1e-9))),
        zeta_min=float(np.min(-osc.real / np.abs(osc))) if len(osc) else 1.0,
        drb=crossing(np.abs(S), 1 / np.sqrt(2), "up"),
        bw=float(bw),
        tau_p=float(max(0.0, -(phase_2x + 180) * np.pi / 180 / max(2 * w180, 1e-6))),
        wc=crossing(np.abs(L), 1.0, "down"),
    )


def analyse(c, axis, K, lin):
    """Compute CONDUIT frequency-domain metrics and closed-loop poles for one inner axis."""
    d, tau, z = lin["d"][axis], lin["tau"], lin["zero"][axis]
    K1, K2, Ka = K
    D, s = c.CTRL_DELAY_S, 1j * W
    _, char_poly = _inner_t_cmd_poly(c, axis, K, lin)

    lead = (tau * s + 1) / (tau * s + 1 + Ka)
    G = np.exp(-D * s) * (1 + z * s) / ((tau * s + 1) * s * (s + d))
    L = lead * (K1 + K2 * s) * G
    base = _freq_metrics(L, K1 * lead * G / (1 + L), char_poly)
    S = base.pop("S")
    T = L * S
    high = W >= 2 * np.pi * c.VIB_FREQ_HZ

    return dict(
        **base,
        zeta_eff=float(K2 / (2 * np.sqrt(max(K1, 1e-9)))),
        T_vib_db=float(20 * np.log10(max(np.max(np.abs(T[high])), 1e-12))),
        throttle_noise=float(np.max(np.abs(lin["g_thr"][axis] * K2 * lead[high] * S[high])) * c.VIB_AMP),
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


def _run_nm_phase(evaluate, x, bounds, trace, phase_idx, phase_spec, xatol=5e-3):
    """Run one Nelder-Mead phase (0=hard, 1=soft, 2=objective) and return updated x."""
    cost, iterations, tol = phase_spec
    if phase_idx == 0 and evaluate(x)[0] <= 1e-6:
        return x

    def record(y):
        h, s, J = evaluate(y)[:3]
        trace.append((phase_idx + 1, J, h, s))

    return minimize(
        lambda y: cost(*evaluate(y)[:3]), x, method="Nelder-Mead",
        bounds=bounds, callback=record,
        options=dict(maxiter=iterations, xatol=xatol, fatol=tol),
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
    bounds = [c.LOG_Q_BOUNDS] * 3
    for i, spec in enumerate(phases):
        x = _run_nm_phase(evaluate, x, bounds, trace, i, spec, xatol=5e-3)
    return _finish_inner(c, evaluate, start, x, trace)


# ---------------------------------------------------------------------------
# Task 3: Stage 2 — Outer-Loop CONDUIT Optimization (Closed Inner Loop)
# ---------------------------------------------------------------------------
def analyse_outer(c, kp, kd, K_roll, K_pitch, lin):
    """Evaluate CONDUIT metrics for outer position loop with closed inner roll & pitch."""
    s = 1j * W
    D, tau = c.CTRL_DELAY_S, lin["tau"]
    all_metrics = []

    for axis, K in (("roll", K_roll), ("pitch", K_pitch)):
        d, z = lin["d"][axis], lin["zero"][axis]
        K1, K2, Ka = K
        num_in, den_in = _inner_t_cmd_poly(c, axis, K, lin)
        char_out = np.polyadd(np.polymul([1.0, 0.0, 0.0], den_in), np.polymul([kd, kp], num_in))

        lead = (tau * s + 1) / (tau * s + 1 + Ka)
        G_in = np.exp(-D * s) * (1 + z * s) / ((tau * s + 1) * s * (s + d))
        L_in = lead * (K1 + K2 * s) * G_in
        T_in = K1 * lead * G_in / (1 + L_in)

        L = (kp + kd * s) * T_in / (s ** 2)
        base = _freq_metrics(L, kp * T_in / (s ** 2) / (1 + L), char_out)
        S = base.pop("S")

        m_in = analyse(c, axis, K, lin)
        high = (W >= 2 * m_in["wc"]) & (W <= 2 * np.pi * c.VIB_FREQ_HZ)
        if not np.any(high):
            high = W >= 2 * m_in["wc"]
        # Inner-loop tilt-cmd sensitivity to 1 cm high-freq position sensor noise
        theta_noise = float(np.max(np.abs((kp + kd * s[high]) / c.GRAVITY * S[high])) * 0.01)

        all_metrics.append(dict(
            **base,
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
    for i, spec in enumerate(phases):
        x = _run_nm_phase(evaluate, x, bounds, trace, i, spec, xatol=1e-3)

    hard, soft, J, kp, kd, m, rows = evaluate(x)
    return dict(wn=float(x[0]), zeta=float(x[1]), KP_POS=float(kp), KD_POS=float(kd),
                J=float(J), hard=float(hard), soft=float(soft), rows=rows, metrics=m, trace=trace)


# ---------------------------------------------------------------------------
# Task 4: Stage 3 — Closed-Loop Step Bisection (XY, Z, Yaw Limits per Tier)
# ---------------------------------------------------------------------------
def _bisect(name, lo, hi, test, steps=8):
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
    for _ in range(steps):
        mid = 0.5 * (a + b)
        failed = check_val(mid)
        if failed:
            b, why = mid, failed
        else:
            a = mid
    return a, dict(info, status="limited by " + ", ".join(why))


def _run_step_sim(c, g, ticks, cmd_fn, init_z=-20.0):
    """Simulate one closed-loop step after 0.5 s hover settle and return logged telemetry."""
    x0 = np.array([0.0, 0.0, init_z] + [0.0] * 9)
    s = plant.initial_state(c, x=x0, omega=missions.hover_omega(c), dod=c.DOD_FULL)
    ctrl = Controller(c, g)
    hover_cmd = np.array([0.0, 0.0, init_z, 0.0, 0.0, 0.0])
    for _ in range(50):
        thr = ctrl.step(s.x, s.v_batt, hover_cmd, True)
        s, _ = plant.step(c, s, thr, True, np.zeros(3))
    log = missions.Log()
    for k in range(ticks):
        cmd = np.asarray(cmd_fn(k), dtype=float)
        thr = ctrl.step(s.x, s.v_batt, cmd, True)
        s, info = plant.step(c, s, thr, True, np.zeros(3))
        missions.log_step(log, (k + 1) * c.DT, s, cmd, True, ctrl, thr, info)
    return log.finish()


def _step_checks(c, log, i_lim, thr_min, thr_max, settle_skip=30, tilt_peak_lim=None, tilt_ss_lim=None):
    """Return list of violated hardware/actuator limits for a Stage 3 step log."""
    failed = []
    if not np.isfinite(log["x"]).all():
        failed.append("nan")
    if log["throttle"].max() > thr_max:
        failed.append("throttle_max")
    if log["throttle"].min() < thr_min:
        failed.append("throttle_min")
    if log["i_batt"][settle_skip:].max() > i_lim:
        failed.append("current")
    # Check sustained ESC/battery clipping after brief initial spin-up transient
    if np.mean((log["throttle_cmd"][settle_skip:] - log["throttle"][settle_skip:]) > 1e-3) > 0.05:
        failed.append("esc_limit")
    if tilt_peak_lim is not None or tilt_ss_lim is not None:
        tilt = np.arccos(np.clip(np.cos(log["x"][:, 3]) * np.cos(log["x"][:, 4]), -1.0, 1.0))
        if tilt_peak_lim is not None and tilt.max() > tilt_peak_lim:
            failed.append("tilt_peak")
        if tilt_ss_lim is not None and tilt[-100:].mean() > tilt_ss_lim:
            failed.append("tilt_cruise")
    return failed


def mission_limits(c, g, tier):
    """Derive tier-specific (XY_SPEED_MAX, Z_SPEED_MAX, YAW_RATE_MAX) from closed-loop steps."""
    idx = TIERS.index(tier)
    c_opt = copy.copy(c)
    c_opt.V_AUTOLAND = 0.0
    i_lim = [0.65, 0.78, 0.90][idx] * c.BATT_I_MAX
    thr_max = [0.62, 0.72, 0.85][idx]
    thr_min = 0.219                                        # Above 0.20 ESC cutoff; allows THROTTLE_FLOOR=0.22
    tilt_peak = c.TILT_MAX + np.radians(1.0)               # Actual peak tilt bound (with <=1 deg step overshoot)
    tilt_ss = [0.45, 0.65, 0.82][idx] * c.TILT_MAX         # Cruise tilt bound preserving accel headroom

    def xy_test(v_xy):
        log = _run_step_sim(
            c_opt, dict(g, XY_SPEED_MAX=v_xy), 1100,
            lambda k: [300.0, 0.0, -20.0, 0.0, 0.0, 0.0],
        )
        failed = _step_checks(c_opt, log, i_lim, thr_min, thr_max,
                              settle_skip=30, tilt_peak_lim=tilt_peak, tilt_ss_lim=tilt_ss)
        vn = log["x"][:, 6]
        vn_ss = float(vn[-100:].mean())
        if vn_ss <= 0.5 or log["t"][np.argmax(vn >= 0.90 * vn_ss)] > 8.0:
            failed.append("rise_time")
        if np.degrees(np.abs(log["x"][-200:, 10])).max() > 1.5:
            failed.append("pitch_osc")
        return failed

    def z_test(v_z):
        log = _run_step_sim(
            c_opt, dict(g, Z_SPEED_MAX=v_z, PILOT_CLIMB_SPEED=v_z), 500,
            lambda k: [0.0, 0.0, -30.0, 0.0, 0.0, 0.0],
        )
        failed = _step_checks(c_opt, log, i_lim, thr_min, thr_max, settle_skip=100)
        up_spd = -log["x"][:, 8]
        up_peak = float(up_spd.max())
        if up_peak < 0.5 * v_z or log["t"][np.argmax(up_spd >= 0.90 * up_peak)] > 2.5:
            failed.append("rise_time")
        return failed

    def yaw_test(r_max):
        ticks = int(np.ceil((np.pi / 2 / r_max + 3.5) / c_opt.DT))
        log = _run_step_sim(
            c_opt, dict(g, YAW_RATE_MAX=r_max), ticks,
            lambda k: [0.0, 0.0, -20.0, 0.0, 0.0, -np.pi / 2],
        )
        i_yaw = [0.50, 0.62, 0.78][idx] * c.BATT_I_MAX
        failed = _step_checks(c_opt, log, i_yaw, thr_min, thr_max, settle_skip=5)
        r_dps = (-np.degrees(log["x"][:, 11]))
        r_peak = float(r_dps.max())
        if r_peak < 0.80 * np.degrees(r_max) or log["t"][np.argmax(r_dps >= 0.90 * r_peak)] > 2.5:
            failed.append("rise_time")
        if abs(r_dps[-1]) > 0.5 or abs(np.degrees(log["x"][-1, 5]) + 90.0) > 1.5:
            failed.append("settled")
        return failed

    xy_speed, xy_rep = _bisect("XY_SPEED_MAX", 3.0, 28.0, xy_test)
    z_speed, z_rep = _bisect("Z_SPEED_MAX", 0.5, 8.0, z_test)
    yaw_rate, yaw_rep = _bisect("YAW_RATE_MAX", np.radians(10.0), np.radians(90.0), yaw_test)
    return xy_speed, z_speed, yaw_rate, dict(xy=xy_rep, z=z_rep, yaw=yaw_rep)


# ---------------------------------------------------------------------------
# Task 5: Full Optimization Pipeline, Report & SHA-Stamped Plots
# ---------------------------------------------------------------------------
def optimize(c, verbose=True, progress=None):
    """Run Stage 1 (inner LQR), Stage 2 (outer CONDUIT), and Stage 3 (step limits)."""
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
            state[key][3] = _run_nm_phase(ev, x, [c.LOG_Q_BOUNDS] * 3, trace, phase_idx, phases[phase_idx])

    results = {}
    for axis, tier in pairs:
        ev, start, _, x, trace = state[axis, tier]
        r = results[axis, tier] = _finish_inner(c, ev, start, x, trace)
        if verbose:
            print(f"{axis:5s} {tier:7s} J={r['J']:.3f} hard={r['hard']:.3f} soft={r['soft']:.3f} at_bound={r['at_bound']}")

    anchors, outer_res, limit_reports = {}, {}, {}
    model = extract_model(c)
    for idx, (alpha, tier) in enumerate(zip(ALPHAS, TIERS)):
        report("objective", 0.62 + 0.13 * idx / len(TIERS))
        g = {f"K_{a.upper()}": results[a, tier]["K"] for a in AXES}
        g["TAU_ACT"] = lin["tau"]
        out = optimize_outer_conduit(c, tier, g["K_ROLL"], g["K_PITCH"], lin)
        outer_res[tier] = out
        g["KP_POS"], g["KD_POS"] = out["KP_POS"], out["KD_POS"]
        g["YAW_RATE_MAX"] = np.radians(30.0)
        g["XY_SPEED_MAX"], g["Z_SPEED_MAX"], g["YAW_RATE_MAX"], limit_reports[tier] = mission_limits(c, dict(g, _model=model), tier)
        g["PILOT_CLIMB_SPEED"] = g["Z_SPEED_MAX"]
        anchors[str(alpha)] = {k: (np.asarray(v).tolist() if np.ndim(v) else float(v)) for k, v in g.items()}
        if verbose:
            lr = limit_reports[tier]
            print(f"{tier:7s} KP_POS={out['KP_POS']:.4f} KD_POS={out['KD_POS']:.4f} "
                  f"wc_out={out['metrics']['wc']:.2f} dm={out['metrics']['disk_margin']:.2f} "
                  f"XY={g['XY_SPEED_MAX']:.2f}m/s ({lr['xy']['status']}) "
                  f"Z={g['Z_SPEED_MAX']:.2f}m/s ({lr['z']['status']}) "
                  f"YAW={np.degrees(g['YAW_RATE_MAX']):.1f}deg/s ({lr['yaw']['status']})")

    report("objective", 0.75)
    return dict(hash=c.HASH, model=model, anchors=anchors), results, outer_res, limit_reports, lin


def _add_feasible_arrows(ax, Xg, Yg, Zgrid, level, keep_above, color, ls, n_arrows=2):
    """Draw constraint-satisfaction arrows on contour lines pointing toward the feasible side."""
    from matplotlib.patches import FancyArrowPatch

    cs = ax.contour(Xg, Yg, Zgrid, levels=[level], colors=[color], linestyles=[ls], linewidths=1.4)
    ax.plot([], [], color=color, ls=ls, lw=1.4, label=None)
    gx_arr, gy_arr = np.gradient(Zgrid, Yg[:, 0], Xg[0, :])
    dx_span = float(Xg.max() - Xg.min())
    dy_span = float(Yg.max() - Yg.min())
    arrow_len = 0.045

    for path in cs.get_paths():
        verts = path.vertices
        if len(verts) < 6:
            continue
        idxs = np.linspace(len(verts) // 5, 4 * len(verts) // 5, n_arrows, dtype=int)
        for idx in np.unique(idxs):
            px, py = float(verts[idx, 0]), float(verts[idx, 1])
            ix = int(np.clip(np.searchsorted(Xg[0, :], px), 0, Xg.shape[1] - 1))
            iy = int(np.clip(np.searchsorted(Yg[:, 0], py), 0, Yg.shape[0] - 1))
            vx = float(gy_arr[iy, ix]) * (1.0 if keep_above else -1.0)
            vy = float(gx_arr[iy, ix]) * (1.0 if keep_above else -1.0)
            norm = np.hypot(vx / max(dx_span, 1e-9), vy / max(dy_span, 1e-9))
            if norm < 1e-12:
                continue
            tx = px + (vx / max(dx_span, 1e-9)) / norm * arrow_len * dx_span
            ty = py + (vy / max(dy_span, 1e-9)) / norm * arrow_len * dy_span
            ax.add_patch(FancyArrowPatch(
                (px, py), (tx, ty), arrowstyle="-|>", mutation_scale=9,
                color=color, linestyle=ls, linewidth=1.2, clip_on=True,
            ))


def _plot_kp_kd_constraints(c, folder, results, outer_res, gains, lin):
    """Plot Kp vs Kd constraint boundaries, feasible arrows, and optimal alpha sweep per axis."""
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

            keys = ("dm", "drp", "zmin", "zeff", "tvib", "noise", "drb", "bw", "taup", "mreal")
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
                    Z["taup"][i, j] = m["tau_p"]
                    Z["mreal"][i, j] = m["max_real"]

            feas = (
                (Z["mreal"] <= -0.05)
                & (Z["dm"] >= c.DISK_MARGIN_MIN) & (Z["drp"] <= c.DRP_MAX_DB)
                & (Z["zmin"] >= c.ZETA_MIN) & (Z["zeff"] <= c.ZETA_EFF_MAX)
                & (Z["tvib"] <= sp_nom["T_vib_max"]) & (Z["noise"] <= sp_nom["vib_thr_max"])
            )
            ax.contourf(K1g, K2g, feas.astype(float), levels=[0.5, 1.5], colors=["#9be39b"], alpha=0.85)
            # Hard constraints = solid ('-'), Soft/target constraints = dashed ('--')
            specs = [
                ("dm", c.DISK_MARGIN_MIN, True, "b", "-", f"DM>={c.DISK_MARGIN_MIN} (hard)"),
                ("drp", c.DRP_MAX_DB, False, "r", "-", f"DRP<={c.DRP_MAX_DB}dB (hard)"),
                ("zmin", c.ZETA_MIN, True, "m", "-", f"zeta_min>={c.ZETA_MIN} (hard)"),
                ("zeff", c.ZETA_EFF_MAX, False, "c", "-", f"zeta_eff<={c.ZETA_EFF_MAX} (hard)"),
                ("noise", sp_nom["vib_thr_max"], False, "orange", "-", "thr_noise (hard)"),
                ("drb", sp_nom["drb_min"], True, "g", "--", "DRB (soft)"),
                ("bw", sp_nom["bw_min"], True, "k", "--", "BW (soft)"),
                ("taup", sp_nom["tau_p_max"], False, "purple", "--", "tau_p (soft)"),
            ]
            for key, lvl, keep_above, col, ls, lbl in specs:
                if Z[key].min() < lvl < Z[key].max():
                    _add_feasible_arrows(ax, K1g, K2g, Z[key], lvl, keep_above, col, ls)
                    ax.plot([], [], color=col, ls=ls, lw=1.4, label=lbl)

            ax.plot(k_pts[:, 0], k_pts[:, 1], "k.-", lw=2, label="alpha sweep")
            for a, tier, mk in zip(ALPHAS, TIERS, ("o", "s", "^")):
                pt = gains_at(gains, a)[f"K_{panel.upper()}"]
                ax.plot(pt[0], pt[1], marker=mk, ms=8, label=f"{tier} (a={a})")
            ax.set(title=f"{panel} (solid=hard, dashed=soft)", xlabel="Kp (K1)", ylabel="Kd (K2)")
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

            Z = {k: np.zeros_like(KPg) for k in ("dm", "drp", "zmin", "wc", "noise", "drb", "bw", "taup")}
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
                    Z["taup"][i, j] = m["tau_p"]

            feas = (
                (Z["dm"] >= c.DISK_MARGIN_MIN) & (Z["drp"] <= c.DRP_MAX_DB)
                & (Z["zmin"] >= c.ZETA_MIN) & (Z["wc"] <= wc_lim) & (Z["noise"] <= 0.5 * c.TILT_MAX)
            )
            ax.contourf(KPg, KDg, feas.astype(float), levels=[0.5, 1.5], colors=["#9be39b"], alpha=0.85)
            for key, lvl, keep_above, col, ls, lbl in (
                ("dm", c.DISK_MARGIN_MIN, True, "b", "-", f"DM>={c.DISK_MARGIN_MIN} (hard)"),
                ("drp", c.DRP_MAX_DB, False, "r", "-", f"DRP<={c.DRP_MAX_DB}dB (hard)"),
                ("zmin", c.ZETA_MIN, True, "m", "-", f"zeta_min>={c.ZETA_MIN} (hard)"),
                ("wc", wc_lim, False, "brown", "-", f"wc<=wc_in/3 ({wc_lim:.2f}, hard)"),
                ("noise", 0.5 * c.TILT_MAX, False, "orange", "-", f"theta_noise<={0.5 * c.TILT_MAX:.2f} (hard)"),
                ("drb", 0.45, True, "g", "--", "DRB>=0.45 (soft)"),
                ("bw", 0.65, True, "k", "--", "BW>=0.65 (soft)"),
                ("taup", 0.40, False, "purple", "--", "tau_p<=0.40 (soft)"),
            ):
                if Z[key].min() < lvl < Z[key].max():
                    _add_feasible_arrows(ax, KPg, KDg, Z[key], lvl, keep_above, col, ls)
                    ax.plot([], [], color=col, ls=ls, lw=1.4, label=lbl)

            ax.plot(kp_pts, kd_pts, "k.-", lw=2, label="alpha sweep")
            for a, tier, mk in zip(ALPHAS, TIERS, ("o", "s", "^")):
                pt = gains_at(gains, a)
                ax.plot(pt["KP_POS"], pt["KD_POS"], marker=mk, ms=8, label=f"{tier} (a={a})")
            ax.set(title="outer position (solid=hard, dashed=soft)", xlabel="KP_POS", ylabel="KD_POS")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=6.5, loc="best")

    axs.ravel()[-1].axis("off")
    fig.suptitle(f"Kp vs Kd Constraints (arrows = feasible side) & Alpha Sweep [hash {c.HASH}]")
    fig.tight_layout()
    fig.savefig(folder / "kp_kd_constraints.png", dpi=100)
    plt.close(fig)


def _plot_inner_objective_vs_alpha(c, folder, gains, lin):
    """Plot hard-only (grey), fully-feasible (green), and Pareto-optimal alpha curve (black)."""
    import matplotlib.pyplot as plt

    alphas_eval = np.linspace(0.0, 1.0, 11)
    alphas_opt = np.linspace(0.0, 1.0, 5)
    grid_q = [np.array([a, b, g]) for a in np.linspace(0.0, 3.5, 6)
              for b in np.linspace(-1.5, 2.0, 6) for g in np.linspace(-2.5, 0.5, 4)]
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

    for ax, axis in zip(axs.ravel(), AXES):
        grid_m = [analyse(c, axis, lqr(c, q, lin["d"][axis], lin["tau"]), lin) for q in grid_q]
        hard_a, hard_j = [], []
        feas_a, feas_j = [], []
        j_opt = []
        for a in alphas_opt:
            r = optimize_axis(c, axis, float(a), lin)
            j_opt.append(r["J"])
            for m in grid_m:
                rows = constraints(c, axis, float(a), m)
                hard_v = max(row[3] for row in rows if row[4])
                soft_v = max(row[3] for row in rows if not row[4])
                if hard_v <= 1e-3:
                    j_val = inner_objective(c, axis, float(a), m)
                    if soft_v <= 1e-3:
                        feas_a.append(float(a))
                        feas_j.append(j_val)
                    else:
                        hard_a.append(float(a))
                        hard_j.append(j_val)

        j_interp = []
        for a in alphas_eval:
            K = gains_at(gains, float(a))[f"K_{axis.upper()}"]
            j_interp.append(inner_objective(c, axis, float(a), analyse(c, axis, K, lin)))

        if hard_a:
            ax.scatter(hard_a, hard_j, c="0.65", s=14, alpha=0.45, label="hard only")
        if feas_a:
            ax.scatter(feas_a, feas_j, c="#22a06b", s=18, alpha=0.70, label="fully feasible")
        ax.plot(alphas_eval, j_interp, "b--", lw=1.6, label="gains_at(alpha) sweep")
        ax.plot(alphas_opt, j_opt, "ko-", ms=5, lw=2.2, label="best feasible (Pareto)")
        for a in ALPHAS:
            K = gains_at(gains, a)[f"K_{axis.upper()}"]
            j_anc = inner_objective(c, axis, a, analyse(c, axis, K, lin))
            ax.plot(a, j_anc, "bs", ms=7, label="anchor" if a == 0.0 else None)
        ax.set(title=f"{axis}: objective J vs alpha (Pareto front)",
               xlabel="alpha (0=soft, 0.5=nominal, 1=crisp)", ylabel="Objective J")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(f"Inner-Loop Objective vs Alpha [hash {c.HASH}]")
    fig.tight_layout()
    fig.savefig(folder / "inner_objective_vs_alpha.png", dpi=100)
    plt.close(fig)


def write_report(c, folder, results, outer_res, limit_reports, gains, lin, progress=None):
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

    text += ["", "## Stage 3: Step-Derived Limits (XY, Z, Yaw)", "| tier | XY_SPEED_MAX (m/s) | Z_SPEED_MAX (m/s) | YAW_RATE_MAX (deg/s) | XY status | Z status | Yaw status |", "|---|---|---|---|---|---|---|"]
    for alpha, tier in zip(("0.0", "0.5", "1.0"), TIERS):
        g = gains["anchors"][alpha]
        lr = limit_reports[tier]
        text.append(
            f"| {tier} | {g['XY_SPEED_MAX']:.2f} | {g['Z_SPEED_MAX']:.2f} | {np.degrees(g['YAW_RATE_MAX']):.1f} | "
            f"{lr['xy']['status']} | {lr['z']['status']} | {lr['yaw']['status']} |"
        )
    (folder / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    # 1. Stage 1 Nelder-Mead traces (with legend, soft-constraint boundary, and optimal marker)
    for idx_k, (key, label) in enumerate(((1, "objective J"), (2, "hard violation"), (3, "soft violation"))):
        fig, axs = plt.subplots(4, 3, figsize=(13, 11))
        for i, axis in enumerate(AXES):
            for j, tier in enumerate(TIERS):
                ax = axs[i, j]
                tr = np.array(results[axis, tier]["trace"])
                if len(tr):
                    ax.plot(tr[:, key], label=label)
                    boundaries = np.flatnonzero(np.diff(tr[:, 0]))
                    for b_idx, k in enumerate(boundaries):
                        phase_from, phase_to = int(tr[k, 0]), int(tr[k + 1, 0])
                        lbl = "soft boundary" if (phase_from == 2 and phase_to == 3) else "phase boundary"
                        ax.axvline(k, color="gray", ls=":", label=lbl if b_idx == len(boundaries) - 1 or phase_from == 2 else None)
                    # Highlight final point (optimal chosen) and soft-boundary point
                    for k in boundaries:
                        if int(tr[k, 0]) == 2 and int(tr[k + 1, 0]) == 3:
                            ax.plot(k, tr[k, key], "gs", ms=6, label="soft-feasible start")
                    ax.plot(len(tr) - 1, tr[-1, key], "r*", ms=9, zorder=5, label="optimal")
                ax.set(title=f"{axis} {tier}", xlabel="iteration", ylabel=label)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=6.5, loc="best")
        fig.suptitle(f"Stage 1 Inner-Loop Trace ({label}) [hash {c.HASH}]")
        fig.tight_layout()
        fig.savefig(folder / f"trace_{label.split()[0]}.png", dpi=90)
        plt.close(fig)
        report(0.78 + 0.04 * (idx_k + 1))

    # 2. Stage 2 outer CONDUIT trace + Stage 3 step bisections (XY, Z, Yaw)
    fig, axs = plt.subplots(4, 3, figsize=(13, 12))
    for j, tier in enumerate(TIERS):
        tr = np.array(outer_res[tier]["trace"])
        if len(tr):
            axs[0, j].plot(tr[:, 1], label="J_out")
            axs[0, j].plot(tr[:, 2], label="hard")
            axs[0, j].plot(len(tr) - 1, tr[-1, 1], "r*", ms=8, label="optimal")
        axs[0, j].set(title=f"outer CONDUIT ({tier})", xlabel="iteration")
        axs[0, j].grid(True, alpha=0.3)
        axs[0, j].legend(fontsize=7)

        for row_idx, (rep_key, title_lbl, unit_lbl, conv) in enumerate((
            ("xy", "XY_SPEED_MAX", "m/s", lambda v: v),
            ("z", "Z_SPEED_MAX", "m/s", lambda v: v),
            ("yaw", "YAW_RATE_MAX", "deg/s", np.degrees),
        ), start=1):
            ax = axs[row_idx, j]
            r = limit_reports[tier]
            for idx_t, (val, failed) in enumerate(r[rep_key]["history"]):
                ax.plot(idx_t, conv(val), "rx" if failed else "go")
            ax.plot([], [], "go", label="pass")
            ax.plot([], [], "rx", label="fail")
            ax.set(title=f"{title_lbl} ({tier})", xlabel="bisection trial", ylabel=unit_lbl)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
    fig.suptitle(f"Stage 2 Outer CONDUIT & Stage 3 Step Bisections [hash {c.HASH}]")
    fig.tight_layout()
    fig.savefig(folder / "stage2_bisection.png", dpi=90)
    plt.close(fig)
    report(0.92)

    # 4. Kp vs Kd constraints & Inner Objective vs Alpha
    _plot_kp_kd_constraints(c, folder, results, outer_res, gains, lin)
    report(0.96)
    _plot_inner_objective_vs_alpha(c, folder, gains, lin)
    report(1.00)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("aircraft", nargs="?", default=str(config.DEFAULT_AIRCRAFT))
    args = ap.parse_args()
    c = config.load(args.aircraft)
    gains, results, outer_res, limit_reports, lin = optimize(c)
    out = config.ROOT / "gains" / f"{c.NAME}.json"
    out.write_text(json.dumps(gains, indent=2), encoding="utf-8")
    folder = config.ROOT / "results" / datetime.now().strftime("%Y%m%d_%H%M%S") / "optimizer"
    write_report(c, folder, results, outer_res, limit_reports, gains, lin)
    print(f"gains  -> {out}\nreport -> {folder}")


if __name__ == "__main__":
    main()
