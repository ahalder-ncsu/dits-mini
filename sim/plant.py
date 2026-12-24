"""Plant physics. Order inside step():
  wind (given) -> rotor inflow -> BEMT CT,CP -> torque -> motor/ESC -> battery
  -> rotor loads -> flat-plate drag -> 6-DOF RK4 -> ground contact
State x = [north, east, down, roll, pitch, yaw, vn, ve, vd, p, q, r]."""
from types import SimpleNamespace
import numpy as np
from .environment import density


def rotation_matrix(phi, theta, psi):
    """Body (FRD) to NED."""
    cf, sf, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(theta), np.sin(theta), np.cos(psi), np.sin(psi)
    return np.array([[ct * cp, sf * st * cp - cf * sp, cf * st * cp + sf * sp],
                     [ct * sp, sf * st * sp + cf * cp, cf * st * sp - sf * cp],
                     [-st, sf * ct, cf * ct]])


# ---- 1. rotor aerodynamics ------------------------------------------------
def rotor_inflow(c, body_vel_air, rates, omega):
    """Advance ratio squared and climb inflow at each hub."""
    p, q, r = rates
    u = body_vel_air[0] - r * c.HUB_Y
    v = body_vel_air[1] + r * c.HUB_X
    w = body_vel_air[2] + p * c.HUB_Y - q * c.HUB_X
    tip = np.maximum(omega * c.R, 0.5)
    return (u * u + v * v) / tip ** 2, -w / tip


def rotor_coefficients(c, mu2, lam_c):
    """CT, CP per rotor. Induced inflow solved by safeguarded Newton (notebook solver)."""
    mu2 = np.clip(np.asarray(mu2, dtype=float), 0.0, c.MU_MAX ** 2)
    a = 0.5 * c.SIGMA * (c.CL0 + c.CLA * c.THETA75) / 3 * (1 + 1.5 * mu2)
    b = 0.25 * c.SIGMA * c.CLA
    hover = 2 * a / (b + np.sqrt(b * b + 8 * a))
    lc = np.clip(lam_c, -0.5 * hover, c.LAMBDA_CLIMB_MAX)
    a_eff = np.maximum(0.0, a - b * lc)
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
    tip2 = (omega * c.R) ** 2
    return ct * rho * c.DISK_AREA * tip2, cp * rho * c.DISK_AREA * c.R * tip2


# ---- 2. motor + ESC -------------------------------------------------------
def motor_step(c, throttle, v_batt, omega, q_load, armed, dt):
    """Frozen-load integration over one tick (notebook model): ESC current limits, 20% cutoff,
    coasting, no regeneration. Returns (omega_next, battery current, duty, mean motor current)."""
    w = np.maximum(0.0, np.asarray(omega, dtype=float))
    load = np.maximum(0.0, q_load) + c.KT * c.MOTOR_I_IDLE * np.tanh(w / 5.0)   # prop + friction
    a = load / c.I_ROTOR
    zero = np.zeros_like(w)
    if not armed:
        return np.maximum(0.0, w - a * dt), 0.0, zero, zero
    cmd = np.clip(np.asarray(throttle, dtype=float), 0.0, 1.0) * c.ESC_SCALE
    v = max(1e-6, float(v_batt))
    emf = c.KE * np.maximum(0.0, w - a * dt)
    d_motor = (emf + c.RM * min(c.MOTOR_I_MAX, c.ESC_PHASE_I_MAX)) / v
    d_esc = (emf + np.sqrt(emf ** 2 + 4 * v * c.RM * c.ETA_ESC * c.ESC_I_MAX)) / (2 * v)
    d_tip = (c.KE * c.OMEGA_TIP_LIMIT + c.RM * load / c.KT) / v
    d = np.clip(np.minimum.reduce([cmd, d_motor, d_esc, d_tip]), 0.0, 1.0)
    # the ESC stops below the cutoff. With soft start the test is on the command, so that the
    # current limit (which holds duty near 6% at standstill) cannot keep a motor stopped.
    def cut(duty):
        return np.where((cmd if c.ESC_SOFT_START else duty) < c.ESC_THROTTLE_CUTOFF, 0.0, duty)

    d = cut(d)

    def pack_current(scale):
        return np.sum(d * scale * np.maximum(0.0, (d * scale * v - emf) / c.RM) / c.ETA_ESC)

    if pack_current(1.0) > c.BATT_I_MAX:
        lo, hi = 0.0, 1.0
        for _ in range(16):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if pack_current(mid) <= c.BATT_I_MAX else (lo, mid)
        d = cut(d * lo)
    vm = d * v
    w_on = vm / c.KE
    coast = np.divide(np.maximum(0.0, w - w_on), a, out=np.full_like(w, np.inf), where=a > 0)
    coast = np.where(w <= w_on, 0.0, np.minimum(dt, coast))
    w_start = np.maximum(0.0, w - a * coast)
    powered = dt - coast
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
    return w_end, float(np.sum(d * i_motor / c.ETA_ESC)), d, i_motor


# ---- 3. battery -----------------------------------------------------------
def pack_ocv(c, dod):
    return float(c.N_SERIES * np.polyval(c.OCV_POLY, 1.0 - np.clip(dod, 0.0, 1.0)))


def pack_resistance(c):
    return c.N_SERIES * c.CELL_R_INTERNAL


def battery_step(c, current, dod, cutoff, dt):
    """Current in; (new depth of discharge, terminal voltage, cutoff latch) out."""
    dod = min(1.0, max(0.0, dod + current * dt / (c.BATT_CAP_AH * 3600 * c.ETA_BATT)))
    v = max(0.0, pack_ocv(c, dod) - current * pack_resistance(c))
    return dod, v, bool(cutoff or v <= c.V_MIN or dod >= c.DOD_END)


# ---- 4. drag --------------------------------------------------------------
def drag_body(c, body_vel_air, rho):
    v = np.asarray(body_vel_air, dtype=float)
    return -0.5 * rho * c.DRAG_CD * c.DRAG_AREA * v * np.abs(v)


# ---- 5. rigid body --------------------------------------------------------
def derivative(c, x, thrust, torque, wind, rho):
    phi, theta, psi = x[3:6]
    vel, (p, q, r) = x[6:9], x[9:12]
    R = rotation_matrix(phi, theta, psi)
    force = drag_body(c, R.T @ (vel - wind), rho)
    force[2] -= thrust
    acc = R @ force / c.MASS + np.array([0, 0, c.GRAVITY])
    ct = max(abs(np.cos(theta)), 1e-3) * (1 if np.cos(theta) >= 0 else -1)
    tt = np.tan(theta) if abs(np.cos(theta)) > 1e-3 else np.sin(theta) / ct
    euler = np.array([p + np.sin(phi) * tt * q + np.cos(phi) * tt * r,
                      np.cos(phi) * q - np.sin(phi) * r,
                      (np.sin(phi) * q + np.cos(phi) * r) / ct])
    wdot = np.array([(torque[0] + (c.IYY - c.IZZ) * q * r) / c.IXX,
                     (torque[1] + (c.IZZ - c.IXX) * p * r) / c.IYY,
                     (torque[2] + (c.IXX - c.IYY) * p * q) / c.IZZ])
    return np.r_[vel, euler, acc, wdot]


def ground_contact(c, x, armed):
    x = x.copy()
    if x[2] >= 0.0:
        x[2] = 0.0
        x[8] = min(0.0, x[8])
        x[3:5] = 0.0
        x[9:11] = 0.0
        if not armed:
            x[11] = 0.0
        x[6:8] *= np.exp(-c.DT / c.TAU_SLIDE)
    return x


# ---- full step ------------------------------------------------------------
def initial_state(c, x=None, omega=None, dod=0.0):
    x = np.zeros(12) if x is None else np.array(x, dtype=float)
    omega = np.zeros(c.N) if omega is None else np.array(omega, dtype=float)
    return SimpleNamespace(x=x, omega=omega, dod=float(dod), v_batt=pack_ocv(c, dod), cutoff=False)


def step(c, s, throttle, armed=True, wind=(0.0, 0.0, 0.0)):
    """Advance one tick. Returns (new_state, info)."""
    dt, wind = c.DT, np.asarray(wind, dtype=float)
    x = s.x
    rho = density(c.FIELD_ELEVATION_M - x[2], c.SEA_LEVEL_DENSITY, c.SEA_LEVEL_TEMP_C, c.GRAVITY)
    body_vel = rotation_matrix(*x[3:6]).T @ (x[6:9] - wind)
    mu2, lam_c = rotor_inflow(c, body_vel, x[9:12], s.omega)
    powered = bool(armed) and not s.cutoff
    active = (s.omega >= c.OMEGA_LOW) & powered
    ct, cp = rotor_coefficients(c, np.where(active, mu2, 0.0), np.where(active, lam_c, 0.0))
    _, q_now = rotor_loads(c, ct, cp, s.omega, rho)
    omega, current, d_eff, i_motor = motor_step(c, throttle, s.v_batt, s.omega, q_now, powered, dt)
    dod, v_batt, cutoff = battery_step(c, current, s.dod, s.cutoff, dt)
    thrust, q_aero = rotor_loads(c, ct, cp, omega, rho)
    q_body = q_aero.copy()
    if c.ROTOR_SPINUP_TORQUE:
        q_body = q_body + c.I_ROTOR * (omega - s.omega) / dt
    torque = np.array([-np.sum(c.HUB_Y * thrust), np.sum(c.HUB_X * thrust), np.sum(c.ROTOR_DIR * q_body)])
    total = float(np.sum(thrust))
    k1 = derivative(c, x, total, torque, wind, rho)
    k2 = derivative(c, x + 0.5 * dt * k1, total, torque, wind, rho)
    k3 = derivative(c, x + 0.5 * dt * k2, total, torque, wind, rho)
    k4 = derivative(c, x + dt * k3, total, torque, wind, rho)
    xn = ground_contact(c, x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), armed and not cutoff)
    new = SimpleNamespace(x=xn, omega=omega, dod=dod, v_batt=v_batt, cutoff=cutoff)
    p_shaft = q_aero * omega
    p_elec = d_eff * s.v_batt * i_motor
    info = dict(throttle=d_eff, rpm=omega * 30 / np.pi, thrust=thrust, torque=q_aero, i_batt=current,
                v_batt=v_batt, soc=1 - dod, p_shaft=p_shaft, p_elec=p_elec, rho=rho, wind=wind)
    return new, info
