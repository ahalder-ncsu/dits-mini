"""Plant physics for one simulation tick.

Pipeline inside step():
  air density & wind -> rotor inflow (per hub) -> BEMT CT, CP -> aero loads
  -> motor/ESC integration -> battery discharge/sag -> spin-up yaw torque
  -> 6-DOF RK4 rigid-body step -> ground contact

State x = [north, east, down, roll, pitch, yaw, vn, ve, vd, p, q, r]  (NED / body FRD).
"""
from types import SimpleNamespace
import numpy as np
from . import inflow
from .environment import density


# ---------------------------------------------------------------------------
# Task 1: Coordinate Frame Transform (Body FRD -> NED)
# ---------------------------------------------------------------------------
def rotation_matrix(phi, theta, psi):
    """Return 3x3 direction cosine matrix rotating Body (FRD) vectors into NED."""
    cf, sf, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    return np.array([
        [ct * cp, sf * st * cp - cf * sp, cf * st * cp + sf * sp],
        [ct * sp, sf * st * sp + cf * cp, cf * st * sp - sf * cp],
        [-st, sf * ct, cf * ct],
    ])


# ---------------------------------------------------------------------------
# Task 2: Rotor Aerodynamics (Inflow, BEMT CT/CP, Thrust & Aero Torque)
# ---------------------------------------------------------------------------
def rotor_inflow(c, body_vel_air, rates, omega):
    """Compute advance ratio squared (mu^2) and climb inflow ratio (lambda_c) per hub.

    body_vel_air may be shape (3,) for uniform CG flow or (N, 3) for per-hub air velocities.
    """
    arr = np.asarray(body_vel_air, dtype=float)
    u0, v0, w0 = (arr[:, 0], arr[:, 1], arr[:, 2]) if arr.ndim == 2 else (arr[0], arr[1], arr[2])
    p, q, r = rates
    hub_z = c.HUB_POS[:, 2]
    u = u0 + q * hub_z - r * c.HUB_Y
    v = v0 + r * c.HUB_X - p * hub_z
    w = w0 + p * c.HUB_Y - q * c.HUB_X
    tip = np.maximum(omega * c.R, 0.5)
    return (u * u + v * v) / tip ** 2, -w / tip


def rotor_coefficients(c, mu2, lam_c):
    """Solve BEMT induced inflow via safeguarded Newton iterations to return (CT, CP)."""
    mu2 = np.clip(np.asarray(mu2, dtype=float), 0.0, c.MU_MAX ** 2)
    a = 0.5 * c.SIGMA * (c.CL0 + c.CLA * c.THETA75) / 3 * (1 + 1.5 * mu2)
    b = 0.25 * c.SIGMA * c.CLA
    hover = 2 * a / (b + np.sqrt(b * b + 8 * a))
    lc = np.clip(lam_c, -0.5 * hover, c.LAMBDA_CLIMB_MAX)
    a_eff = np.maximum(0.0, a - b * lc)

    # Safeguarded Newton-bisection solve for induced inflow lambda_i
    lo, hi = np.zeros_like(a_eff), a_eff / b
    li = np.minimum(hover, hi)
    for _ in range(c.BEMT_ITERS):
        total = lc + li
        speed = np.sqrt(np.maximum(mu2 + total ** 2, 1e-16))
        f = 2 * li * speed + b * li - a_eff
        df = 2 * speed + 2 * li * total / speed + b
        lo, hi = np.where(f < 0, li, lo), np.where(f > 0, li, hi)
        new = li - f / np.maximum(df, 1e-12)
        li = np.where(np.abs(f) < 1e-13, li, np.where((new >= lo) & (new <= hi), new, 0.5 * (lo + hi)))

    ct = np.maximum(0.0, a_eff - b * li)
    cp = np.maximum(0.0, c.INDUCED_FACTOR * li * ct + lc * ct + c.SIGMA * c.CD0 / 8 * (1 + 4.65 * mu2))
    return ct, cp


def rotor_loads(c, ct, cp, omega, rho):
    """Convert (CT, CP) and rotor speeds omega [rad/s] into thrust [N] and aero torque [Nm]."""
    tip2 = (omega * c.R) ** 2
    return ct * rho * c.DISK_AREA * tip2, cp * rho * c.DISK_AREA * c.R * tip2


# ---------------------------------------------------------------------------
# Task 3: Motor & ESC Dynamics (Duty Limits, Cutoff, Coasting, Spin-Up)
# ---------------------------------------------------------------------------
def _limit_esc_duty(c, cmd, v, emf, load):
    """Clamp throttle commands to motor, ESC, tip-Mach, cutoff, and pack-current limits."""
    d_motor = (emf + c.RM * min(c.MOTOR_I_MAX, c.ESC_PHASE_I_MAX)) / v
    d_esc = (emf + np.sqrt(emf ** 2 + 4 * v * c.RM * c.ETA_ESC * c.ESC_I_MAX)) / (2 * v)
    d_tip = (c.KE * c.OMEGA_TIP_LIMIT + c.RM * load / c.KT) / v
    d = np.clip(np.minimum.reduce([cmd, d_motor, d_esc, d_tip]), 0.0, 1.0)

    # Soft-start checks cutoff against raw command so standstill current limit cannot stall startup
    def apply_cutoff(duty):
        return np.where((cmd if c.ESC_SOFT_START else duty) < c.ESC_THROTTLE_CUTOFF, 0.0, duty)

    d = apply_cutoff(d)

    # Scale down all ESC duties uniformly if total battery draw exceeds BATT_I_MAX
    def pack_current(scale):
        return np.sum(d * scale * np.maximum(0.0, (d * scale * v - emf) / c.RM) / c.ETA_ESC)

    if pack_current(1.0) > c.BATT_I_MAX:
        lo, hi = 0.0, 1.0
        for _ in range(16):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if pack_current(mid) <= c.BATT_I_MAX else (lo, mid)
        d = apply_cutoff(d * lo)
    return d


def _integrate_rotor_speed(c, d, v, w, load, a, dt):
    """Integrate rotor speed over dt: passive coast (no regen) followed by powered spin-up."""
    vm = d * v
    w_on = vm / c.KE                                        # Back-EMF match speed where ESC conducts
    coast = np.divide(np.maximum(0.0, w - w_on), a, out=np.full_like(w, np.inf), where=a > 0)
    coast = np.where(w <= w_on, 0.0, np.minimum(dt, coast))
    w_start = np.maximum(0.0, w - a * coast)
    powered = dt - coast

    # Exact 1st-order electrical-mechanical integration during powered sub-interval
    tau = c.I_ROTOR * c.RM / (c.KT * c.KE)
    w_ss = (vm - c.RM * load / c.KT) / c.KE
    ratio = np.divide(-w_ss, w_start - w_ss, out=np.ones_like(w), where=(w_ss < 0) & (w_start > w_ss))
    t_stop = -tau * np.log(np.clip(ratio, 1e-300, 1.0))
    moving = np.where(w_ss < 0, np.minimum(powered, t_stop), powered)
    decay = -np.expm1(-moving / tau)
    w_end = np.maximum(0.0, w_start + (w_ss - w_start) * decay)
    w_end = np.where(moving < powered, 0.0, w_end)

    integral = w_ss * moving + (w_start - w_ss) * tau * decay
    i_motor = np.maximum(0.0, (vm * powered - c.KE * integral) / (c.RM * dt))
    return w_end, i_motor


def motor_step(c, throttle, v_batt, omega, q_load, armed, dt):
    """Frozen-load integration over dt. Returns (omega_next, i_batt, duty, i_motor)."""
    w = np.maximum(0.0, np.asarray(omega, dtype=float))
    load = np.maximum(0.0, q_load) + c.KT * c.MOTOR_I_IDLE * np.tanh(w / 5.0)
    a = load / c.I_ROTOR
    zero = np.zeros_like(w)
    if not armed:
        return np.maximum(0.0, w - a * dt), 0.0, zero, zero

    cmd = np.clip(np.asarray(throttle, dtype=float), 0.0, 1.0) * c.ESC_SCALE
    v = max(1e-6, float(v_batt))
    emf = c.KE * np.maximum(0.0, w - a * dt)
    d = _limit_esc_duty(c, cmd, v, emf, load)
    w_end, i_motor = _integrate_rotor_speed(c, d, v, w, load, a, dt)
    return w_end, float(np.sum(d * i_motor / c.ETA_ESC)), d, i_motor


# ---------------------------------------------------------------------------
# Task 4: Battery Pack Discharge, Voltage Sag & Cutoff Latch
# ---------------------------------------------------------------------------
def pack_ocv(c, dod):
    """Open-circuit pack voltage [V] at depth of discharge dod in [0, 1]."""
    return float(c.N_SERIES * np.polyval(c.OCV_POLY, 1.0 - np.clip(dod, 0.0, 1.0)))


def pack_resistance(c):
    """Total series pack internal resistance [ohm]."""
    return c.N_SERIES * c.CELL_R_INTERNAL


def battery_step(c, current, dod, cutoff, dt):
    """Advance pack state one tick. Returns (new_dod, terminal_voltage, cutoff_latch)."""
    dod = min(1.0, max(0.0, dod + current * dt / (c.BATT_CAP_AH * 3600 * c.ETA_BATT)))
    v = max(0.0, pack_ocv(c, dod) - current * pack_resistance(c))
    return dod, v, bool(cutoff or v <= c.V_MIN or dod >= c.DOD_END)


# ---------------------------------------------------------------------------
# Task 5: Fuselage Flat-Plate Drag, 6-DOF Rigid-Body ODE & Ground Contact
# ---------------------------------------------------------------------------
def drag_body(c, body_vel_air, rho):
    """Body-frame quadratic flat-plate drag force [N]."""
    v = np.asarray(body_vel_air, dtype=float)
    return -0.5 * rho * c.DRAG_CD * c.DRAG_AREA * v * np.abs(v)


def derivative(c, x, thrust, torque, wind, rho, body_force=None, v_wake_cg=None):
    """Compute 12-state derivative dx/dt for [pos_ned, euler, vel_ned, rates_body]."""
    phi, theta, psi = x[3:6]
    vel, (p, q, r) = x[6:9], x[9:12]
    R = rotation_matrix(phi, theta, psi)
    wind_cg = wind.mean(axis=0) if np.ndim(wind) == 2 else np.asarray(wind, dtype=float)

    # Both R.T @ (vel - wind_cg) and v_wake_cg are in Body FRD (+z down)
    vel_air_body = R.T @ (vel - wind_cg)
    if v_wake_cg is not None:
        vel_air_body = vel_air_body - np.asarray(v_wake_cg, dtype=float)
    force = drag_body(c, vel_air_body, rho)
    if body_force is not None:
        force = force + np.asarray(body_force, dtype=float)
    else:
        force[2] -= thrust                                  # Thrust acts along body -z (up)
    acc = R @ force / c.MASS + np.array([0, 0, c.GRAVITY])

    # Guard cos(theta) against pitch = +-90 deg gimbal singularity
    ct = max(abs(np.cos(theta)), 1e-3) * (1 if np.cos(theta) >= 0 else -1)
    tt = np.tan(theta) if abs(np.cos(theta)) > 1e-3 else np.sin(theta) / ct
    euler = np.array([
        p + np.sin(phi) * tt * q + np.cos(phi) * tt * r,
        np.cos(phi) * q - np.sin(phi) * r,
        (np.sin(phi) * q + np.cos(phi) * r) / ct,
    ])
    wdot = np.array([
        (torque[0] + (c.IYY - c.IZZ) * q * r) / c.IXX,
        (torque[1] + (c.IZZ - c.IXX) * p * r) / c.IYY,
        (torque[2] + (c.IXX - c.IYY) * p * q) / c.IZZ,
    ])
    return np.r_[vel, euler, acc, wdot]


def ground_contact(c, x, armed):
    """Clamp vehicle on flat z=0 ground plane and damp horizontal sliding."""
    x = x.copy()
    if x[2] >= 0.0:
        x[2] = 0.0
        x[8] = min(0.0, x[8])                               # Prevent sinking below ground
        x[3:5] = 0.0                                        # Level roll & pitch on skids
        x[9:11] = 0.0
        if not armed:
            x[11] = 0.0
        x[6:8] *= np.exp(-c.DT / c.TAU_SLIDE)               # Ground friction decay
    return x


# ---------------------------------------------------------------------------
# Task 6: State Initializer & Full Physics Step (RK4)
# ---------------------------------------------------------------------------
def initial_state(c, x=None, omega=None, dod=0.0, lam=None):
    """Create initial plant state namespace at rest or given state/RPM/DOD/inflow."""
    x = np.zeros(12) if x is None else np.array(x, dtype=float)
    omega = np.zeros(c.N) if omega is None else np.array(omega, dtype=float)
    if lam is None:
        lam = np.zeros((c.N, 3))
        if np.any(omega >= c.OMEGA_LOW):
            a = 0.5 * c.SIGMA * (c.CL0 + c.CLA * c.THETA75) / 3.0
            b = 0.25 * c.SIGMA * c.CLA
            lam[:, 0] = np.where(omega >= c.OMEGA_LOW, 2.0 * a / (b + np.sqrt(b * b + 8.0 * a)), 0.0)
    else:
        lam = np.array(lam, dtype=float)
    return SimpleNamespace(x=x, omega=omega, lam=lam, dod=float(dod), v_batt=pack_ocv(c, dod), cutoff=False)


def step(c, s, throttle, armed=True, wind=(0.0, 0.0, 0.0)):
    """Advance plant physics by one DT tick. Accepts CG wind (3,) or per-hub wind (N, 3)."""
    dt = c.DT
    wind = np.asarray(wind, dtype=float)
    wind_cg = wind.mean(axis=0) if wind.ndim == 2 else wind
    x = s.x
    lam_prev = getattr(s, "lam", np.zeros((c.N, 3)))

    # 1. Air density, per-hub relative airflow in body FRD, and off-disk wake interference
    rho = density(c.FIELD_ELEVATION_M - x[2], c.SEA_LEVEL_DENSITY, c.SEA_LEVEL_TEMP_C, c.GRAVITY)
    R = rotation_matrix(*x[3:6])
    body_vel = ((x[6:9] - wind) @ R) if wind.ndim == 2 else R.T @ (x[6:9] - wind)
    powered = bool(armed) and not s.cutoff

    if getattr(c, "ROTOR_MODEL", "dynamic_inflow") == "bemt":
        mu2, lam_c = rotor_inflow(c, body_vel, x[9:12], s.omega)
        active = (s.omega >= c.OMEGA_LOW) & powered
        ct, cp = rotor_coefficients(c, np.where(active, mu2, 0.0), np.where(active, lam_c, 0.0))
        _, q_now = rotor_loads(c, ct, cp, s.omega, rho)
        omega, current, d_eff, i_motor = motor_step(c, throttle, s.v_batt, s.omega, q_now, powered, dt)
        dod, v_batt, cutoff = battery_step(c, current, s.dod, s.cutoff, dt)
        thrust, q_aero = rotor_loads(c, ct, cp, omega, rho)
        q_body = q_aero + (c.I_ROTOR * (omega - s.omega) / dt if c.ROTOR_SPINUP_TORQUE else 0.0)
        torque = np.array([-np.sum(c.HUB_Y * thrust), np.sum(c.HUB_X * thrust), np.sum(c.ROTOR_DIR * q_body)])
        total = float(np.sum(thrust))
        lam_next = np.zeros((c.N, 3))
        lam_int = np.zeros((c.N, 3))
        v_wake_cg = np.zeros(3)
        hub_forces = np.column_stack([np.zeros(c.N), np.zeros(c.N), -thrust])
        hub_moments = np.column_stack([np.zeros(c.N), np.zeros(c.N), c.ROTOR_DIR * q_aero])
        force_body = None
    else:
        if getattr(c, "WAKE_INTERACTION", True) or getattr(c, "WAKE_CG_DRAG", True):
            lam_int, v_wake_cg = inflow.rotor_interference(c, lam_prev, body_vel, x[9:12], s.omega)
            if not getattr(c, "WAKE_INTERACTION", True):
                lam_int = np.zeros((c.N, 3))
            if not getattr(c, "WAKE_CG_DRAG", True):
                v_wake_cg = np.zeros(3)
        else:
            lam_int, v_wake_cg = np.zeros((c.N, 3)), np.zeros(3)

        # 2. Rotor aerodynamics (3-state Pitt-Peters + analytical BET), motor/ESC, and battery sag
        out_now = inflow.inflow_rhs(c, lam_prev, body_vel, x[9:12], s.omega, rho, lam_int=lam_int)
        q_now = out_now["q_aero"]
        omega, current, d_eff, i_motor = motor_step(c, throttle, s.v_batt, s.omega, q_now, powered, dt)
        dod, v_batt, cutoff = battery_step(c, current, s.dod, s.cutoff, dt)
        lam_next = inflow.step_inflow(c, lam_prev, body_vel, x[9:12], omega, rho, dt, lam_int=lam_int)
        out = inflow.inflow_rhs(c, lam_next, body_vel, x[9:12], omega, rho, lam_int=lam_int)

        # 3. Full hub forces (T, H) & moments (Mx, My, Q_aero + spin-up) summed at CG
        spinning = omega >= 1.0
        thrust = np.where(spinning, out["thrust"], 0.0)
        q_aero = np.where(spinning, out["q_aero"], 0.0)
        hub_forces = np.where(spinning[:, None], out["hub_forces"], 0.0)
        hub_moments = np.where(spinning[:, None], out["hub_moments"], 0.0)

        force_body = hub_forces.sum(axis=0)
        q_body = q_aero + (c.I_ROTOR * (omega - s.omega) / dt if c.ROTOR_SPINUP_TORQUE else 0.0)
        torque = np.cross(c.HUB_POS, hub_forces).sum(axis=0) + hub_moments.sum(axis=0)
        torque[2] = np.sum(c.ROTOR_DIR * q_body)
        total = float(np.sum(thrust))

    # 4. 6-DOF RK4 rigid-body integration and ground contact
    k1 = derivative(c, x, total, torque, wind_cg, rho, body_force=force_body, v_wake_cg=v_wake_cg)
    k2 = derivative(c, x + 0.5 * dt * k1, total, torque, wind_cg, rho, body_force=force_body, v_wake_cg=v_wake_cg)
    k3 = derivative(c, x + 0.5 * dt * k2, total, torque, wind_cg, rho, body_force=force_body, v_wake_cg=v_wake_cg)
    k4 = derivative(c, x + dt * k3, total, torque, wind_cg, rho, body_force=force_body, v_wake_cg=v_wake_cg)
    xn = ground_contact(c, x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), armed and not cutoff)
    xn[5] = (xn[5] + np.pi) % (2 * np.pi) - np.pi          # Wrap yaw to [-pi, pi) (+-180 deg)

    new = SimpleNamespace(x=xn, omega=omega, lam=lam_next, dod=dod, v_batt=v_batt, cutoff=cutoff)
    info = dict(
        throttle=d_eff,
        rpm=omega * 30 / np.pi,
        i_batt=current,
        v_batt=v_batt,
        soc=1 - dod,
        p_shaft=q_aero * omega,
        p_elec=d_eff * s.v_batt * i_motor,
        wind=wind_cg,
        lam=lam_next,
        lam_int=lam_int,
        v_wake_cg=v_wake_cg,
        thrust=thrust,
        hub_forces=hub_forces,
        hub_moments=hub_moments,
    )
    return new, info
