"""Atmosphere (ISA lapse rate), power-law wind shear, and per-hub Dryden turbulence."""
from collections import deque
import numpy as np

FT = 0.3048
AGL_MAX_M = 1000 * FT                                       # Dryden low-altitude ceiling [m]
MSL_MIN_M, MSL_MAX_M = 0.0, 11000.0                         # Troposphere ceiling [m]


# ---------------------------------------------------------------------------
# Task 1: ISA Troposphere Air Density
# ---------------------------------------------------------------------------
def density(msl_m, rho0, temp0_c, g=9.81):
    """ISA troposphere air density [kg/m^3] from MSL altitude [m], clamped to 0..11 km."""
    h = float(np.clip(msl_m, MSL_MIN_M, MSL_MAX_M))
    t0 = temp0_c + 273.15
    return rho0 * (1.0 - 0.0065 * h / t0) ** (g / (287.05 * 0.0065) - 1.0)


# ---------------------------------------------------------------------------
# Task 2: Power-Law Boundary-Layer Steady Wind Profile
# ---------------------------------------------------------------------------
def steady_wind(steady_ned, agl_m, ref_height_m=10.0, shear_exp=0.143, agl_floor_m=0.5):
    """Scale reference steady wind [N, E, D] by height (h/h_ref)^p, clamped at agl_floor_m."""
    steady = np.asarray(steady_ned, dtype=float)
    h = np.clip(np.asarray(agl_m, dtype=float), agl_floor_m, AGL_MAX_M)
    scale = (h / ref_height_m) ** shear_exp if shear_exp > 0.0 else np.ones_like(h)
    if np.ndim(h) == 0:
        return steady * float(scale)
    return scale[:, None] * steady


# ---------------------------------------------------------------------------
# Task 3: MIL-F-8785C Dryden Turbulence Length Scales & RMS Intensities
# ---------------------------------------------------------------------------
def dryden_params(agl_m, intensity_pct, steady_speed, agl_floor_m=0.5):
    """Return length scales L [m] and RMS gust intensities sig [m/s] for (u, v, w).

    Uses actual height clamped at agl_floor_m to avoid z=0 singularity, and sets
    vertical sigma_w = (intensity_pct / 100) * steady_speed.
    """
    h_ft = np.clip(np.asarray(agl_m, dtype=float), agl_floor_m, AGL_MAX_M) / FT
    sw = (float(intensity_pct) / 100.0) * np.asarray(steady_speed, dtype=float)
    k = 0.177 + 0.000823 * h_ft
    L = np.stack([h_ft / k ** 1.2, h_ft / k ** 1.2, h_ft], axis=-1) * FT
    sig = np.stack([sw / k ** 0.4, sw / k ** 0.4, sw], axis=-1)
    return L, sig


# ---------------------------------------------------------------------------
# Task 4: Stateful Wind & Coherent Per-Hub Dryden Turbulence (Taylor's Hypothesis)
# ---------------------------------------------------------------------------
class Wind:
    """Steady wind with power-law shear plus coherent spatial Dryden turbulence."""

    def __init__(self, steady_ned, intensity_pct=0.0, seed=1,
                 ref_height_m=10.0, shear_exp=0.143, agl_floor_m=0.5):
        self.steady = np.array(steady_ned, dtype=float)
        self.intensity_pct = float(intensity_pct)
        self.seed = seed
        self.ref_height_m = ref_height_m
        self.shear_exp = shear_exp
        self.agl_floor_m = agl_floor_m
        self.reset()

    def reset(self):
        """Re-seed RNG, reset unit-variance filter states, and clear spatial buffer."""
        self.rng = np.random.default_rng(self.seed)
        n = self.rng.standard_normal(5)
        self.u = n[0]
        # Steady-state covariance Cholesky init for the 2nd-order (v, w) shaping filters
        self.vw = [np.array([0.5 * a, 0.25 * a + 0.4330127 * b]) for a, b in (n[1:3], n[3:5])]
        self.s_cg = 0.0
        self.s_lead = 0.0
        self.buf = deque()

    def _advance_unit_gust(self, L_cg, V, dt, record=True):
        """Advance unit-variance (u, v, w) Dryden filters by ds = V * dt along the flow."""
        n = self.rng.standard_normal(5)

        # Longitudinal gust u: exact discrete 1st-order Gauss-Markov filter
        a = np.exp(-V * dt / L_cg[0])
        self.u = a * self.u + np.sqrt(1 - a * a) * n[0]
        gust = [self.u, 0.0, 0.0]

        # Lateral (v) & vertical (w) gusts: exact discrete 2nd-order shaping filters
        for i in (1, 2):
            h = dt * V / L_cg[i]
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
            gust[i] = np.sqrt(3) * x[0] + (1 - np.sqrt(3)) * x[1]

        self.s_lead += V * dt
        if record:
            self.buf.append((self.s_lead, gust[0], gust[1], gust[2]))
        return np.array(gust)

    def _to_ned(self, gust_flow, d):
        """Rotate flow-frame (u, v, w) gusts into NED using horizontal flow unit vector d."""
        gu, gv, gw = gust_flow[..., 0], gust_flow[..., 1], gust_flow[..., 2]
        return np.stack([gu * d[0] - gv * d[1], gu * d[1] + gv * d[0], gw], axis=-1)

    def step(self, agl_m, vel_ned, dt, hub_offsets_ned=None):
        """Advance one tick and return NED air velocity: (3,) at CG or (N, 3) per rotor hub."""
        steady_cg = steady_wind(self.steady, agl_m, self.ref_height_m, self.shear_exp, self.agl_floor_m)
        if self.intensity_pct <= 0.0:
            if hub_offsets_ned is None:
                return steady_cg
            agl_hubs = float(agl_m) - np.asarray(hub_offsets_ned, dtype=float)[:, 2]
            return steady_wind(self.steady, agl_hubs, self.ref_height_m, self.shear_exp, self.agl_floor_m)

        rel = np.asarray(vel_ned, dtype=float) - steady_cg
        rel_norm = float(np.linalg.norm(rel))
        V = max(rel_norm, 1.0)                              # 1 m/s floor so filter evolves in hover

        L_cg, sig_cg = dryden_params(agl_m, self.intensity_pct, np.linalg.norm(steady_cg), self.agl_floor_m)
        d = rel[:2] if np.linalg.norm(rel[:2]) > 0.1 else np.array([1.0, 0.0])
        d = d / np.linalg.norm(d)

        # Scalar CG-only mode (returns shape (3,))
        if hub_offsets_ned is None:
            g_unit = self._advance_unit_gust(L_cg, V, dt, record=False)
            return steady_cg + self._to_ned(sig_cg * g_unit, d)

        # Coherent per-hub spatial mode (returns shape (N, 3)): sample frozen field at each hub
        offsets = np.asarray(hub_offsets_ned, dtype=float)
        lookahead = max(2.0, float(np.max(np.linalg.norm(offsets, axis=1))) + 0.5)
        if not self.buf:
            ds_init = max(V * dt, 0.05)
            dt_init = ds_init / V
            self.s_lead = -lookahead
            while self.s_lead < lookahead:
                self._advance_unit_gust(L_cg, V, dt_init)
        self.s_cg += V * dt
        while self.s_lead < self.s_cg + lookahead:
            self._advance_unit_gust(L_cg, V, dt)
        while len(self.buf) > 2 and self.buf[1][0] < self.s_cg - lookahead:
            self.buf.popleft()

        # Project each hub's 3D NED offset onto the relative airflow axis
        rel_hat = rel / rel_norm if rel_norm > 0.1 else np.array([d[0], d[1], 0.0])
        s_hubs = self.s_cg + offsets @ rel_hat
        arr = np.asarray(self.buf)
        g_unit = np.column_stack([np.interp(s_hubs, arr[:, 0], arr[:, j]) for j in (1, 2, 3)])

        agl_hubs = float(agl_m) - offsets[:, 2]
        steady_hubs = steady_wind(self.steady, agl_hubs, self.ref_height_m, self.shear_exp, self.agl_floor_m)
        _, sig_hubs = dryden_params(agl_hubs, self.intensity_pct, np.linalg.norm(steady_hubs, axis=1), self.agl_floor_m)
        return steady_hubs + self._to_ned(sig_hubs * g_unit, d)
