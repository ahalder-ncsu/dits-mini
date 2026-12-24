"""Atmosphere (lapse rate), steady wind and Dryden turbulence (MIL-F-8785C low altitude)."""
import numpy as np

FT = 0.3048
W20_KT = {"light": 15.0, "moderate": 30.0, "severe": 45.0}
AGL_MIN_M, AGL_MAX_M = 10 * FT, 1000 * FT      # Dryden low-altitude validity
MSL_MIN_M, MSL_MAX_M = 0.0, 11000.0            # troposphere


def density(msl_m, rho0, temp0_c, g=9.81):
    """ISA troposphere density with user sea-level values. Height is clamped to 0..11 km."""
    h = float(np.clip(msl_m, MSL_MIN_M, MSL_MAX_M))
    t0 = temp0_c + 273.15
    return rho0 * (1.0 - 0.0065 * h / t0) ** (g / (287.05 * 0.0065) - 1.0)


def dryden_params(agl_m, level):
    """Length scales (m) and intensities (m/s) for u, v, w."""
    h = float(np.clip(agl_m, AGL_MIN_M, AGL_MAX_M)) / FT
    if level == "off":
        sw = 0.0
    elif isinstance(level, str):
        sw = 0.1 * W20_KT[level] * 0.514444
    else:
        sw = float(level)
    k = 0.177 + 0.000823 * h
    L = np.array([h / k ** 1.2, h / k ** 1.2, h]) * FT
    sig = np.array([sw / k ** 0.4, sw / k ** 0.4, sw])
    return L, sig


class Wind:
    """Call step() once per tick to get the air velocity in NED."""

    def __init__(self, steady_ned, level="off", seed=1):
        self.steady = np.array(steady_ned, dtype=float)
        self.level, self.seed = level, seed
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        n = self.rng.standard_normal(5)
        self.u = n[0]                                   # unit-variance state
        self.vw = [np.array([0.5 * a, 0.25 * a + 0.4330127 * b]) for a, b in (n[1:3], n[3:5])]

    def step(self, agl_m, vel_ned, dt):
        L, sig = dryden_params(agl_m, self.level)
        rel = np.asarray(vel_ned, dtype=float) - self.steady
        V = max(float(np.linalg.norm(rel)), 1.0)        # 1 m/s floor for hover
        n = self.rng.standard_normal(5)
        # u: first-order filter
        a = np.exp(-V * dt / L[0])
        self.u = a * self.u + np.sqrt(1 - a * a) * n[0]
        gust = [sig[0] * self.u, 0.0, 0.0]
        # v, w: second-order filter, exact discretisation (states scaled by tau)
        for i in (1, 2):
            h = dt * V / L[i]
            e = np.exp(-h)
            e2 = e * e
            q11 = (1 - e2) / 2
            q12 = (1 - (1 + 2 * h) * e2) / 4
            q22 = (1 - (1 + 2 * h + 2 * h * h) * e2) / 4
            l11 = np.sqrt(q11)
            l21 = q12 / l11
            l22 = np.sqrt(max(q22 - l21 * l21, 0.0))
            x = self.vw[i - 1]
            z = n[2 * i - 1:2 * i + 1]
            p, q = x
            x[0] = e * p + l11 * z[0]
            x[1] = e * (h * p + q) + l21 * z[0] + l22 * z[1]
            gust[i] = sig[i] * (np.sqrt(3) * x[0] + (1 - np.sqrt(3)) * x[1])
        # gust axes: u along the horizontal relative flow, v to its right, w down
        d = rel[:2] if np.linalg.norm(rel[:2]) > 0.1 else np.array([1.0, 0.0])
        d = d / np.linalg.norm(d)
        return self.steady + np.array([gust[0] * d[0] - gust[1] * d[1],
                                       gust[0] * d[1] + gust[1] * d[0], gust[2]])
