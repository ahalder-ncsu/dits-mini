"""3-state Pitt-Peters dynamic inflow, analytical rigid-blade BET, and off-disk wake.

Conventions (Body FRD: +x forward, +y right, +z down):
  - ROTOR_DIR[i]: reaction torque sign on body (+z down). Thus spin direction
    about +z down is s_i = -ROTOR_DIR[i] (+1 = CW from above, -1 = CCW).
  - Wind-aligned rotor azimuth psi_bar is measured in the direction of rotation
    from aft (psi_bar = 0 aft, pi/2 advancing, pi fore, 3*pi/2 retreating).
  - Pitt-Peters inflow states per rotor: lam = [lam_0, lam_s, lam_c] with
    lam(r_bar, psi_bar) = lam_0 + r_bar * (lam_s * sin(psi_bar) + lam_c * cos(psi_bar)).
  - Positive lam_c means stronger downwash aft (psi_bar = 0) and weaker fore
    (psi_bar = pi), producing a nose-up hub pitching moment My > 0 for both CW and CCW.
"""
import numpy as np

M_DIAG = np.array([128.0 / (75.0 * np.pi), 16.0 / (45.0 * np.pi), 16.0 / (45.0 * np.pi)])
_SAMPLE_PSI = np.array([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi])
_SAMPLE_SIN = np.sin(_SAMPLE_PSI)
_SAMPLE_COS = np.cos(_SAMPLE_PSI)
_V_EPS = 1e-3
_OMEGA_MIN = 1.0


# ---------------------------------------------------------------------------
# Task 1: Wind-Aligned Rotor Frame & Pitt-Peters Matrices
# ---------------------------------------------------------------------------
def wind_frame(c, body_vel_air, rates, omega):
    """Return per-hub wind-frame kinematics and unit basis vectors in Body FRD."""
    arr = np.asarray(body_vel_air, dtype=float)
    u0, v0, w0 = (arr[:, 0], arr[:, 1], arr[:, 2]) if arr.ndim == 2 else (arr[0], arr[1], arr[2])
    p, q, r = rates
    hub_z = c.HUB_POS[:, 2]
    u = u0 + q * hub_z - r * c.HUB_Y
    v = v0 + r * c.HUB_X - p * hub_z
    w = w0 + p * c.HUB_Y - q * c.HUB_X

    omega_arr = np.asarray(omega, dtype=float)
    v_tip = omega_arr * c.R
    tip_safe = np.maximum(v_tip, 0.5)
    v_xy = np.hypot(u, v)
    mu = np.clip(v_xy / tip_safe, 0.0, c.MU_MAX)
    lam_climb = -w / tip_safe

    # Horizontal motion direction ex_w (opposite freestream) and +90 deg CW right vector
    moving = v_xy > 1e-6
    ex_x = np.where(moving, u / np.maximum(v_xy, 1e-6), 1.0)
    ex_y = np.where(moving, v / np.maximum(v_xy, 1e-6), 0.0)
    er_x, er_y = -ex_y, ex_x

    # Angular rates projected into wind frame -> linear inflow gradient across rigid disk
    p_w = p * ex_x + q * ex_y
    q_w = p * er_x + q * er_y
    spin = -c.ROTOR_DIR
    om_safe = np.maximum(omega_arr, 0.5 / c.R)
    lam_rate_s = spin * p_w / om_safe
    lam_rate_c = -q_w / om_safe

    return dict(
        u=u, v=v, w=w, v_tip=v_tip, tip_safe=tip_safe, mu=mu, lam_climb=lam_climb,
        ex_x=ex_x, ex_y=ex_y, er_x=er_x, er_y=er_y, spin=spin,
        lam_rate_s=lam_rate_s, lam_rate_c=lam_rate_c,
    )


def pitt_peters_matrices(mu, lam_0_flow):
    """Compute wake skew chi, mass-flow (VT, Vm), and [L(chi)]^-1 for each rotor.

    Uses the SPD-positive Peters-HaQuang convention (S = diag(1, -1, -1) applied to
    Pitt-Peters 1981) so M_DIAG is strictly positive and [L(chi)] has positive diagonal
    with skew-symmetric (1,3)/(3,1) coupling: L_31 > 0 gives lam_c > 0 in forward flight.
    """
    lam_pos = np.maximum(lam_0_flow, 0.0)
    chi = np.arctan2(mu, np.maximum(lam_pos, _V_EPS))
    vt = np.sqrt(mu ** 2 + lam_pos ** 2 + _V_EPS ** 2)
    vm = (mu ** 2 + 2.0 * lam_pos ** 2 + _V_EPS ** 2) / vt

    n = len(mu)
    L = np.zeros((n, 3, 3))
    c_chi = np.cos(chi)
    k_chi = (15.0 * np.pi / 64.0) * np.tan(0.5 * chi)
    L[:, 0, 0] = 0.5
    L[:, 0, 2] = -k_chi
    L[:, 1, 1] = 4.0 / (1.0 + c_chi)
    L[:, 2, 0] = k_chi
    L[:, 2, 2] = 4.0 * c_chi / (1.0 + c_chi)
    L_inv = np.linalg.inv(L)
    return chi, vt, vm, L_inv


# ---------------------------------------------------------------------------
# Task 2: Analytical Rigid-Blade BET & Shared inflow_rhs()
# ---------------------------------------------------------------------------
def bet_coeffs(c, mu, lam0, lams, lamc):
    """Analytical BET (CT, CL_pp, CM_pp, CH_aft, CY_adv, CQ) for rigid linear-inflow blades.

    Clamps effective normal inflow lam0 >= 0 and CT <= CT_max (cl_max = 1.4 stall guard)
    so rapid descent at low omega cannot produce unphysical negative-inflow thrust spikes.
    Returns Pitt-Peters RHS moments (CL_pp, CM_pp) = int r*(sin, cos)*dCT so that
    lam_s, lam_c provide positive aerodynamic damping, and physical nose-up pitching
    moment is My_wind = -q_ref * R * CM_pp (> 0 for lamc > 0).
    """
    a = c.CLA
    theta_eff = c.CL0 / a + c.THETA75
    sa = 0.5 * c.SIGMA * a
    lam0_pos = np.maximum(lam0, 0.0)

    ct_raw = np.maximum(0.0, sa * (theta_eff * (1.0 / 3.0 + 0.5 * mu ** 2) - 0.5 * lam0_pos - 0.25 * mu * lams))
    ct_max = 0.5 * c.SIGMA * 1.4 * (1.0 / 3.0 + 0.5 * mu ** 2)
    ct = np.minimum(ct_raw, ct_max)
    stall = np.where(ct_raw > 1e-12, ct / np.maximum(ct_raw, 1e-12), 1.0)

    cl_pp = stall * sa * (theta_eff * mu / 3.0 - 0.25 * mu * lam0_pos - 0.125 * lams)
    cm_pp = stall * sa * (-0.125 * lamc)

    ch_ind = stall * sa * (theta_eff * (0.5 * mu * lam0_pos + lams / 6.0) - 0.5 * lam0_pos * lams)
    ch_aft = 0.25 * c.SIGMA * c.CD0 * mu + ch_ind
    cy_adv = stall * sa * lamc * (-theta_eff / 6.0 + 0.5 * lam0_pos)

    cq_ind = c.INDUCED_FACTOR * (lam0_pos * ct + lams * cl_pp + lamc * cm_pp + mu * ch_ind)
    cq = np.maximum(0.0, cq_ind + (c.SIGMA * c.CD0 / 8.0) * (1.0 + 4.65 * mu ** 2))
    return ct, cl_pp, cm_pp, ch_aft, cy_adv, cq


def inflow_rhs(c, lam, body_vel_air, rates, omega, rho, lam_int=None, wf=None):
    """Shared inflow residual & hub wrench helper used by both plant.step() and trim.py.

    Note: lam_int (N, 3) enters ONLY the BET inflow and mass-flow (VT, Vm), never LHS lam.
    Returns dict with Pitt-Peters residual `res = [V][L]^-1 lam - C_aero`, forces &
    moments per rotor in Body FRD, `C_aero`, `VL_inv`, `active`, and `wf`.
    """
    wf = wind_frame(c, body_vel_air, rates, omega) if wf is None else wf
    lam = np.asarray(lam, dtype=float)
    lint = np.zeros((c.N, 3)) if lam_int is None else np.asarray(lam_int, dtype=float)

    mu = wf["mu"]
    a_h = 0.5 * c.SIGMA * (c.CL0 + c.CLA * c.THETA75) / 3.0
    b_h = 0.25 * c.SIGMA * c.CLA
    lam_hov = 2.0 * a_h / (b_h + np.sqrt(b_h * b_h + 8.0 * a_h))
    lam_climb = np.clip(wf["lam_climb"], -0.5 * lam_hov, c.LAMBDA_CLIMB_MAX)
    lam0_eff = lam[:, 0] + lint[:, 0] + lam_climb
    lams_eff = lam[:, 1] + lint[:, 1] + wf["lam_rate_s"]
    lamc_eff = lam[:, 2] + lint[:, 2] + wf["lam_rate_c"]

    ct, cl_pp, cm_pp, ch_aft, cy_adv, cq = bet_coeffs(c, mu, lam0_eff, lams_eff, lamc_eff)
    c_aero = np.column_stack([ct, cl_pp, cm_pp])

    _, vt, vm, L_inv = pitt_peters_matrices(mu, lam0_eff)
    V_mat = np.zeros((c.N, 3, 3))
    V_mat[:, 0, 0] = vt
    V_mat[:, 1, 1] = vm
    V_mat[:, 2, 2] = vm
    VL_inv = V_mat @ L_inv
    res = np.einsum("nij,nj->ni", VL_inv, lam) - c_aero

    # Convert wind-frame hub loads to Body FRD
    omega_arr = np.asarray(omega, dtype=float)
    active = omega_arr >= _OMEGA_MIN
    tip2 = np.where(active, wf["v_tip"] ** 2, 0.0)
    f_ref = rho * c.DISK_AREA * tip2
    m_ref = f_ref * c.R

    thrust = ct * f_ref
    h_aft = ch_aft * f_ref
    y_adv = cy_adv * f_ref
    q_aero = cq * m_ref

    # Force in Body FRD: thrust along -z, H-force along -ex_w, side force along -spin*er_w
    spin = wf["spin"]
    ex_x, ex_y, er_x, er_y = wf["ex_x"], wf["ex_y"], wf["er_x"], wf["er_y"]
    fx = -h_aft * ex_x - y_adv * spin * er_x
    fy = -h_aft * ex_y - y_adv * spin * er_y
    fz = -thrust
    hub_forces = np.column_stack([fx, fy, fz])

    # Hub aero roll/pitch moments:
    # Advancing side (+sin psi_bar) lift tilts disk away from advancing side -> +spin * cl_pp about ex_w
    # Positive nose-up pitch moment about +er_w corresponds to -cm_pp (> 0 when lam_c > 0)
    m_adv_roll = spin * cl_pp * m_ref
    m_nose_up = -cm_pp * m_ref
    mx = m_adv_roll * ex_x + m_nose_up * er_x
    my = m_adv_roll * ex_y + m_nose_up * er_y
    mz = c.ROTOR_DIR * q_aero
    hub_moments = np.column_stack([mx, my, mz])

    return dict(
        res=res, c_aero=c_aero, VL_inv=VL_inv, wf=wf, active=active,
        thrust=thrust, q_aero=q_aero, hub_forces=hub_forces, hub_moments=hub_moments,
        lam0_eff=lam0_eff,
    )


# ---------------------------------------------------------------------------
# Task 3: Semi-Implicit Dynamic Inflow Step
# ---------------------------------------------------------------------------
def step_inflow(c, lam, body_vel_air, rates, omega, rho, dt, lam_int=None, powered=True):
    """Advance 3-state Pitt-Peters inflow lam (N, 3) over dt via semi-implicit Euler."""
    lam = np.asarray(lam, dtype=float)
    omega_arr = np.asarray(omega, dtype=float)
    out = inflow_rhs(c, lam, body_vel_air, rates, omega_arr, rho, lam_int=lam_int)
    # Keep integrating Pitt-Peters while rotor spins above OMEGA_LOW even when disarmed
    active = omega_arr >= c.OMEGA_LOW

    if not getattr(c, "DYNAMIC_INFLOW", True):
        # Quasi-steady Pitt-Peters solve (2 fixed-point updates on V_T/L(chi))
        lam_ss = lam.copy()
        for _ in range(3):
            cur = inflow_rhs(c, lam_ss, body_vel_air, rates, omega_arr, rho, lam_int=lam_int, wf=out["wf"])
            sa = 0.5 * c.SIGMA * c.CLA
            mu = cur["wf"]["mu"]
            J_aero = np.zeros((c.N, 3, 3))
            J_aero[:, 0, 0] = 0.5 * sa
            J_aero[:, 0, 1] = 0.25 * sa * mu
            J_aero[:, 1, 0] = 0.25 * sa * mu
            J_aero[:, 1, 1] = 0.125 * sa
            J_aero[:, 2, 2] = 0.125 * sa
            rhs_0 = cur["c_aero"] + np.einsum("nij,nj->ni", J_aero, lam_ss)
            A = cur["VL_inv"] + J_aero
            lam_ss = np.where(active[:, None], np.linalg.solve(A, rhs_0[..., None])[..., 0], 0.0)
        return lam_ss

    # Linearized aerodynamic damping d(-C_aero)/d(lam) for unconditionally stable step
    sa = 0.5 * c.SIGMA * c.CLA
    mu = out["wf"]["mu"]
    J_aero = np.zeros((c.N, 3, 3))
    J_aero[:, 0, 0] = 0.5 * sa
    J_aero[:, 0, 1] = 0.25 * sa * mu
    J_aero[:, 1, 0] = 0.25 * sa * mu
    J_aero[:, 1, 1] = 0.125 * sa
    J_aero[:, 2, 2] = 0.125 * sa

    m_dt = np.zeros((c.N, 3, 3))
    om_safe = np.maximum(omega_arr, _OMEGA_MIN)
    for k in range(3):
        m_dt[:, k, k] = M_DIAG[k] / (om_safe * dt)

    A = m_dt + out["VL_inv"] + J_aero
    # Evaluate forcing at lam_k: A * (lam_{k+1} - lam_k) = -res_k
    dlam = np.linalg.solve(A, -out["res"][..., None])[..., 0]
    lam_next = lam + dlam
    decay = np.exp(-dt / 0.05)
    lam_next = np.where(active[:, None], lam_next, lam * decay)
    lam_next[:, 0] = np.maximum(lam_next[:, 0], 0.0)
    return lam_next


# ---------------------------------------------------------------------------
# Task 4: Off-Disk Oblate Spheroidal Wake & 4-Point Rotor-Rotor Coupling
# ---------------------------------------------------------------------------
def offdisk_velocity(c, lam, body_vel_air, rates, omega, query_pts_body, wf=None, return_per_rotor=False):
    """Evaluate Pitt-Peters off-disk induced velocity [m/s] (Body +z down) at query points.

    query_pts_body: shape (K, 3) in Body FRD.
    Returns shape (K, 3) summed over active rotors, or (N, K, 3) if return_per_rotor=True.
    """
    pts = np.atleast_2d(np.asarray(query_pts_body, dtype=float))
    K = len(pts)
    wf = wind_frame(c, body_vel_air, rates, omega) if wf is None else wf
    lam = np.asarray(lam, dtype=float)
    omega_arr = np.asarray(omega, dtype=float)
    active = omega_arr >= _OMEGA_MIN

    # Transform query points into each rotor's wind-aligned normalized frame (x_aft, y_adv, z_down)
    dp = pts[None, :, :] - c.HUB_POS[:, None, :]  # (N, K, 3)
    spin = wf["spin"][:, None]
    ex_x, ex_y = wf["ex_x"][:, None], wf["ex_y"][:, None]
    er_x, er_y = wf["er_x"][:, None], wf["er_y"][:, None]

    x_aft = -(dp[:, :, 0] * ex_x + dp[:, :, 1] * ex_y) / c.R
    y_adv = -(dp[:, :, 0] * (spin * er_x) + dp[:, :, 1] * (spin * er_y)) / c.R
    z_dn = dp[:, :, 2] / c.R

    # Oblate spheroidal coordinates (nu >= 0, |eta| <= 1)
    r2 = x_aft ** 2 + y_adv ** 2
    d1 = r2 + z_dn ** 2 - 1.0
    nu2 = 0.5 * (d1 + np.sqrt(d1 ** 2 + 4.0 * z_dn ** 2))
    nu = np.sqrt(np.maximum(nu2, 0.0))
    eta = np.where(
        nu > 1e-6,
        np.clip(z_dn / np.maximum(nu, 1e-12), -1.0, 1.0),
        np.sign(z_dn) * np.sqrt(np.maximum(0.0, 1.0 - r2)),
    )
    r_perp = np.sqrt(np.maximum(r2, 1e-16))
    sin_p = np.where(r2 > 1e-14, y_adv / r_perp, 0.0)
    cos_p = np.where(r2 > 1e-14, x_aft / r_perp, 0.0)

    # Potential dome via Legendre functions:
    # g_disk = |eta|*sqrt(1+nu^2)/sqrt(nu^2+eta^2) is 1 across the disk (nu=0, |eta|>0),
    # 1 along the upstream axis, and 0 at z=0 outside the disk (eta=0, nu>0), matching
    # Biot-Savart of a semi-infinite vortex cylinder at hover.
    arccot = 0.5 * np.pi - np.arctan(nu)
    q0 = 1.0 - nu * arccot
    q1 = (2.0 / np.pi) * ((1.0 + nu ** 2) * arccot - nu)
    rad_lat = np.sqrt(np.maximum(0.0, 1.0 - eta ** 2))
    g_disk = np.abs(eta) * np.sqrt(1.0 + nu ** 2) / np.sqrt(nu ** 2 + eta ** 2 + 1e-6)
    lam_pot = g_disk * (
        lam[:, 0:1] * q0
        + rad_lat * q1 * (lam[:, 1:2] * sin_p + lam[:, 2:3] * cos_p)
    )

    # Skewed wake far-field planar induction (downwash aft x_aft>0, upwash fore x_aft<0)
    lam_pos = np.maximum(lam[:, 0], _V_EPS)
    chi = np.arctan2(wf["mu"], lam_pos)[:, None]
    r_sph = np.sqrt(r2 + z_dn ** 2 + 1e-4)
    lam_skew_plane = 0.25 * lam[:, 0:1] * np.sin(chi) * (x_aft / r_sph) / (1.0 + nu ** 2)

    # Skewed downstream wake shadow (z_dn > 0, shifted aft by z_dn * tan(chi))
    xw = x_aft - np.maximum(z_dn, 0.0) * np.tan(chi)
    rw = np.sqrt(xw ** 2 + y_adv ** 2)
    rw_safe = np.maximum(rw, 1e-8)
    rim_gate = 0.5 * (1.0 - np.tanh((rw - 1.0) / 0.15)) * (z_dn > 0.0)
    accel = 1.0 + np.maximum(z_dn, 0.0) / np.sqrt(z_dn ** 2 + 1.0)
    r_lin = np.minimum(rw, 1.0)
    lam_core = lam[:, 0:1] + r_lin * (lam[:, 1:2] * (y_adv / rw_safe) + lam[:, 2:3] * (xw / rw_safe))

    decay_r = float(getattr(c, "WAKE_DECAY_RADII", 0.0))
    if decay_r > 0.0:
        s_wake = np.maximum(z_dn, 0.0) / np.maximum(np.cos(chi), 0.15)
        decay = np.exp(-s_wake / decay_r)
    else:
        decay = 1.0

    # Smooth handoff: potential dome upstream/off-disk + skewed wake core downstream
    lam_wake = rim_gate * np.maximum(0.0, accel - g_disk * q0) * lam_core * decay
    lam_off = lam_pot + (1.0 - rim_gate) * lam_skew_plane * (z_dn >= -0.25) + lam_wake
    v_tip = wf["v_tip"][:, None]
    vz = np.where(active[:, None], v_tip * lam_off, 0.0)

    # Smooth horizontal radial inflow (potential sink + wake streamtube contraction)
    lam_r_pot = -0.5 * lam[:, 0:1] * r_perp / (r2 + z_dn ** 2 + 1.0) ** 1.5
    d_accel = np.where(z_dn > 0.0, (z_dn ** 2 + 1.0) ** (-1.5), 0.0)
    lam_r_wake = -0.5 * rw * rim_gate * d_accel * lam_core * decay
    lam_x_aft = lam_r_pot * cos_p + lam_r_wake * (xw / rw_safe)
    lam_y_adv = lam_r_pot * sin_p + lam_r_wake * (y_adv / rw_safe)
    vx = np.where(active[:, None], -v_tip * (lam_x_aft * ex_x + lam_y_adv * (spin * er_x)), 0.0)
    vy = np.where(active[:, None], -v_tip * (lam_x_aft * ex_y + lam_y_adv * (spin * er_y)), 0.0)

    vel = np.stack([vx, vy, vz], axis=-1)
    return vel if return_per_rotor else vel.sum(axis=0)


def _fuselage_plate_points(c):
    """Return 27 Body-FRD sample points (3x3 per Y-Z, X-Z, X-Y fuselage plate centered at CG)."""
    lx = 0.5 * float(c.FUSELAGE_LENGTH)
    wy = 0.5 * float(c.FUSELAGE_WIDTH)
    hz = 0.5 * float(c.FUSELAGE_HEIGHT)
    g = np.array([-2.0 / 3.0, 0.0, 2.0 / 3.0])
    u, v = np.meshgrid(g, g, indexing="ij")
    u, v = u.ravel(), v.ravel()
    yz = np.column_stack([np.zeros(9), wy * u, hz * v])
    xz = np.column_stack([lx * u, np.zeros(9), hz * v])
    xy = np.column_stack([lx * u, wy * v, np.zeros(9)])
    return np.vstack([yz, xz, xy])


def fuselage_wake_velocity(c, lam, body_vel_air, rates, omega, wf=None):
    """Return plate-averaged Body-FRD wake velocity [vx_YZ, vy_XZ, vz_XY] at CG plates."""
    pts = _fuselage_plate_points(c)
    vel = offdisk_velocity(c, lam, body_vel_air, rates, omega, pts, wf=wf, return_per_rotor=False)
    return np.array([vel[0:9, 0].mean(), vel[9:18, 1].mean(), vel[18:27, 2].mean()])


def compute_interference(c, lam, body_vel_air, rates, omega, wf=None):
    """Return (lam_int (N,3), v_int_xy (N,2), v_wake_fuse (3,)) honoring WAKE_* flags."""
    N = c.N
    lam_int = np.zeros((N, 3))
    v_int_xy = np.zeros((N, 2))
    v_wake_fuse = np.zeros(3)
    want_rotor = getattr(c, "WAKE_INTERACTION", True) and N > 1
    want_fuse = getattr(c, "WAKE_CG_DRAG", True)
    if not (want_rotor or want_fuse):
        return lam_int, v_int_xy, v_wake_fuse

    wf = wind_frame(c, body_vel_air, rates, omega) if wf is None else wf
    if want_rotor:
        r_s = 0.75 * c.R
        spin = wf["spin"][:, None]
        pts = np.zeros((N, 4, 3))
        pts[:, :, 0] = c.HUB_X[:, None] - r_s * (
            wf["ex_x"][:, None] * _SAMPLE_COS[None, :] + spin * wf["er_x"][:, None] * _SAMPLE_SIN[None, :]
        )
        pts[:, :, 1] = c.HUB_Y[:, None] - r_s * (
            wf["ex_y"][:, None] * _SAMPLE_COS[None, :] + spin * wf["er_y"][:, None] * _SAMPLE_SIN[None, :]
        )
        pts[:, :, 2] = c.HUB_POS[:, 2:3]

        vel_all = offdisk_velocity(
            c, lam, body_vel_air, rates, omega, pts.reshape(-1, 3), wf=wf, return_per_rotor=True
        ).reshape(N, N, 4, 3)
        mask = (~np.eye(N, dtype=bool))[:, :, None]
        vel_other = (vel_all * mask[..., None]).sum(axis=0)  # (N, 4, 3)
        vz_other = vel_other[:, :, 2]
        v_int_xy = vel_other[:, :, :2].mean(axis=1)

        lam_pts = vz_other / wf["tip_safe"][:, None]
        lam_int[:, 0] = lam_pts.mean(axis=1)
        lam_int[:, 1] = (lam_pts @ _SAMPLE_SIN) / (2.0 * 0.75)
        lam_int[:, 2] = (lam_pts @ _SAMPLE_COS) / (2.0 * 0.75)

    if want_fuse:
        v_wake_fuse = fuselage_wake_velocity(c, lam, body_vel_air, rates, omega, wf=wf)

    return lam_int, v_int_xy, v_wake_fuse


def effective_body_vel(body_vel_air, v_int_xy):
    """Apply per-rotor horizontal wake interference v_int_xy (N,2) to body_vel_air."""
    arr = np.asarray(body_vel_air, dtype=float)
    out = np.broadcast_to(arr, (len(v_int_xy), 3)).copy() if arr.ndim == 1 else arr.copy()
    out[:, :2] -= v_int_xy
    return out


def rotor_interference(c, lam, body_vel_air, rates, omega, wf=None):
    """Return (lam_int (N, 3), v_wake_fuse (3,)) via 4-point 0.75R & fuselage-plate sampling."""
    lam_int, _, v_wake_fuse = compute_interference(c, lam, body_vel_air, rates, omega, wf=wf)
    return lam_int, v_wake_fuse
