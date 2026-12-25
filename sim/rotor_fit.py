"""Fit blade lift/drag offsets (cl0, cd0) from static thrust-stand data.

Only cl0 and cd0 are fitted via least squares; lift-curve slope CLA stays fixed
because static hover data alone cannot separate cl0 and CLA.
"""
import csv
import numpy as np
from scipy.optimize import least_squares


# ---------------------------------------------------------------------------
# Task 1: Convert propeller geometric pitch to blade angle at 75% radius
# ---------------------------------------------------------------------------
def theta75(pitch_inch, diameter_m):
    """Blade pitch angle [rad] at 75% radius from geometric pitch [in] and diameter [m]."""
    return float(np.arctan(0.42 * pitch_inch * 0.0254 / diameter_m))


# ---------------------------------------------------------------------------
# Task 2: Static hover BEMT model (CT, CP)
# ---------------------------------------------------------------------------
def static_coeffs(cl0, cd0, theta, sigma, cla, kappa):
    """Hover thrust and power coefficients (CT, CP) from blade-element momentum theory."""
    a = 0.5 * sigma * (cl0 + cla * theta) / 3.0
    b = 0.25 * sigma * cla
    lam = 2.0 * a / (b + np.sqrt(b * b + 8.0 * a))  # analytical hover inflow
    ct = a - b * lam
    cp = kappa * lam * ct + sigma * cd0 / 8.0
    return ct, cp


# ---------------------------------------------------------------------------
# Task 3: Parse and unit-normalize static thrust-stand CSV data
# ---------------------------------------------------------------------------
def read_stand(path, throttle_pct):
    """Return averaged (throttle[%], rpm, thrust[N], torque[Nm]) at requested throttle points.

    Matches columns by keyword and converts 0..1 throttle or kgf/g thrust to SI units.
    """
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(line for line in f if line.strip() and not line.startswith("#")))
    head = [h.strip().lower() for h in rows[0]]

    def column(key):
        hits = [i for i, h in enumerate(head) if key in h]
        if not hits:
            raise ValueError(f"{path}: no column containing '{key}' in header {rows[0]}")
        return hits[0]

    idx = [column(k) for k in ("throttle", "rpm", "thrust", "torque")]
    data = np.array([[float(r[i].replace("%", "")) for i in idx] for r in rows[1:]])
    if data[:, 0].max() <= 1.0:
        data[:, 0] *= 100.0
    unit = head[idx[2]]
    if "kg" in unit:
        data[:, 2] *= 9.80665
    elif "(g" in unit or unit.endswith("_g"):
        data[:, 2] *= 9.80665e-3

    out = []
    for t in throttle_pct:
        near = data[np.abs(data[:, 0] - t) <= 2.0]
        if len(near) == 0:
            raise ValueError(f"{path}: no row within 2% of {t}% throttle")
        out.append(near.mean(axis=0))
    out = np.array(out)
    return out[:, 0], out[:, 1], out[:, 2], out[:, 3]


# ---------------------------------------------------------------------------
# Task 4: Least-squares fit of (cl0, cd0) against measured thrust and torque
# ---------------------------------------------------------------------------
def fit(rpm, thrust, torque, radius, theta, sigma, cla, kappa, rho):
    """Fit blade cl0 and cd0 to static thrust/torque measurements; return fit summary dict."""
    w = rpm * np.pi / 30.0
    area = np.pi * radius ** 2

    def model(p):
        ct, cp = static_coeffs(p[0], p[1], theta, sigma, cla, kappa)
        tip2 = (w * radius) ** 2
        return ct * rho * area * tip2, cp * rho * area * radius * tip2

    def residual(p):
        t, q = model(p)
        return np.r_[(t - thrust) / thrust, (q - torque) / torque]  # relative error balance

    sol = least_squares(residual, x0=[0.2, 0.012], bounds=([-1.0, 0.0], [1.5, 0.1]))
    t_fit, q_fit = model(sol.x)
    return {
        "cl0": float(sol.x[0]),
        "cd0": float(sol.x[1]),
        "thrust": thrust,
        "thrust_fit": t_fit,
        "torque_fit": q_fit,
        "rms_pct": float(100 * np.sqrt(np.mean(sol.fun ** 2))),
        "at_bound": bool(np.any(sol.active_mask != 0)),
    }
