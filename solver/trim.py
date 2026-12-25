"""Steady 6-DOF trim solver (straight, climb/descent, and steady coordinated turns).

Run:
  python -m solver.trim --speed 20
  python -m solver.trim --speed 10 2 -1 --psi-dot 0.2
"""
import argparse
import numpy as np
from scipy.optimize import least_squares
from sim import config, inflow, plant
from sim.controller import mixer_matrix


# ---------------------------------------------------------------------------
# Task 1: Solve 6-DOF Steady Equilibrium (Translational + Coordinated Turn)
# ---------------------------------------------------------------------------
def _solve_aero_equilibrium(c, vel, psi_dot, wind):
    """Solve [roll, pitch, thrust, Mx, My, Mz, lam_0..lam_{N-1}] for steady flight."""
    alloc = np.linalg.pinv(mixer_matrix(c))
    # Centripetal NED acceleration [0, 0, psi_dot] x vel for steady circular turn (0 if straight/hover)
    a_req = np.array([-psi_dot * vel[1], psi_dot * vel[0], 0.0])

    # Analytical hover inflow initial guess for lam[:, 0]
    a_h = 0.5 * c.SIGMA * (c.CL0 + c.CLA * c.THETA75) / 3.0
    b_h = 0.25 * c.SIGMA * c.CLA
    lam_hov = max(1e-4, float(2.0 * a_h / (b_h + np.sqrt(b_h * b_h + 8.0 * a_h))))

    def evaluate(z):
        phi, theta = z[0], z[1]
        # Body angular rates [p, q, r] corresponding to Euler rates [0, 0, psi_dot]
        rates = psi_dot * np.array([
            -np.sin(theta),
            np.sin(phi) * np.cos(theta),
            np.cos(phi) * np.cos(theta),
        ])
        x = np.r_[0, 0, -10, phi, theta, 0, vel, rates]
        thrust_cmd = alloc @ (np.array([z[2], z[3], z[4], z[5]]) * [c.MASS * c.GRAVITY, 10, 10, 1])
        omega = np.sqrt(np.maximum(thrust_cmd, 0.01) / c.HOVER_A)
        lam = z[6:].reshape(c.N, 3)

        body = plant.rotation_matrix(*x[3:6]).T @ (vel - wind)
        if getattr(c, "WAKE_INTERACTION", True) or getattr(c, "WAKE_CG_DRAG", True):
            lam_int, v_wake_cg = inflow.rotor_interference(c, lam, body, rates, omega)
            if not getattr(c, "WAKE_INTERACTION", True):
                lam_int = np.zeros((c.N, 3))
            if not getattr(c, "WAKE_CG_DRAG", True):
                v_wake_cg = np.zeros(3)
        else:
            lam_int, v_wake_cg = np.zeros((c.N, 3)), np.zeros(3)

        out = inflow.inflow_rhs(c, lam, body, rates, omega, c.RHO, lam_int=lam_int)
        force_body = out["hub_forces"].sum(axis=0)
        torque = np.cross(c.HUB_POS, out["hub_forces"]).sum(axis=0) + out["hub_moments"].sum(axis=0)
        torque[2] = np.sum(c.ROTOR_DIR * out["q_aero"])
        d = plant.derivative(
            c, x, out["thrust"].sum(), torque, wind, c.RHO,
            body_force=force_body, v_wake_cg=v_wake_cg,
        )
        res = np.r_[d[6:9] - a_req, d[9:12], out["res"].ravel()]
        return x, omega, out, lam, lam_int, v_wake_cg, res

    z0 = np.zeros(6 + 3 * c.N)
    z0[:6] = [0.0, -0.01, 1.0, 0.0, 0.0, 0.0]
    z0[6::3] = lam_hov
    lb = np.full(6 + 3 * c.N, -np.inf)
    ub = np.full(6 + 3 * c.N, np.inf)
    lb[6::3] = 1e-4

    sol = least_squares(lambda z: evaluate(z)[6], z0, bounds=(lb, ub), x_scale="jac", xtol=1e-12, ftol=1e-12)
    return evaluate(sol.x)


# ---------------------------------------------------------------------------
# Task 2: Solve Electrical Sag Fixed Point & Assemble Performance Summary
# ---------------------------------------------------------------------------
def trim(c, speed=0.0, psi_dot=0.0, wind=(0.0, 0.0, 0.0), dod=None):
    """Solve trim for scalar forward speed [m/s] or 3D NED velocity [vn, ve, vd] and psi_dot [rad/s]."""
    if np.ndim(speed) == 0:
        vel = np.array([float(speed), 0.0, 0.0])
    else:
        vel = np.array(speed, dtype=float)
        if vel.shape != (3,):
            raise ValueError("speed must be a scalar or 3-element [vn, ve, vd] velocity")

    dod = c.DOD_FULL if dod is None else dod
    wind = np.array(wind, dtype=float)
    psi_dot = float(psi_dot)
    x, omega, out, lam, lam_int, v_wake_cg, res = _solve_aero_equilibrium(c, vel, psi_dot, wind)
    thrust, q = out["thrust"], out["q_aero"]

    # Steady motor current & voltage, then iterate V_batt = OCV - I * R_pack
    load = q + c.KT * c.MOTOR_I_IDLE
    i_motor = load / c.KT
    vm = c.KE * omega + c.RM * i_motor
    v = plant.pack_ocv(c, dod)
    for _ in range(50):
        current = np.sum(vm * i_motor / c.ETA_ESC) / v
        v = plant.pack_ocv(c, dod) - current * plant.pack_resistance(c)

    throttle = vm / v
    p_shaft = q * omega
    power = p_shaft.sum()
    speed_mag = float(np.linalg.norm(vel))
    body_air = plant.rotation_matrix(*x[3:6]).T @ (vel - wind) - v_wake_cg
    drag = float(np.linalg.norm(plant.drag_body(c, body_air, c.RHO)))

    return dict(
        speed=speed_mag, vel=vel, psi_dot=psi_dot, x=x, omega=omega, rpm=omega * 30 / np.pi,
        thrust=thrust, torque=q, throttle=throttle,
        v_batt=v, i_batt=current, p_shaft=p_shaft, p_elec=vm * i_motor,
        p_aero=power, lde=c.MASS * c.GRAVITY * speed_mag / power,
        residual=float(np.abs(res).max()),
        feasible=bool(np.abs(res).max() < 1e-4 and throttle.max() <= 1 and current <= c.BATT_I_MAX),
        drag=drag,
        lam=lam, lam_int=lam_int, v_wake_cg=v_wake_cg,
        hub_forces=out["hub_forces"], hub_moments=out["hub_moments"],
    )


# ---------------------------------------------------------------------------
# Task 3: Command-Line Trim Check
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--speed", nargs="+", type=float, default=[0.0],
                    help="forward speed [m/s] or 3D NED velocity [vn ve vd] [m/s]")
    ap.add_argument("--psi-dot", type=float, default=0.0, help="steady turn/yaw rate [rad/s]")
    ap.add_argument("--aircraft", default=str(config.DEFAULT_AIRCRAFT))
    a = ap.parse_args()
    if len(a.speed) not in (1, 3):
        ap.error("--speed expects 1 value (forward) or 3 values (vn ve vd)")
    speed = a.speed[0] if len(a.speed) == 1 else a.speed
    r = trim(config.load(a.aircraft), speed, psi_dot=a.psi_dot)
    print(f"vel {np.round(r['vel'], 2).tolist()} m/s (|V|={r['speed']:.2f}), "
          f"psi_dot {r['psi_dot']:.3f} rad/s ({np.degrees(r['psi_dot']):.1f} deg/s), "
          f"feasible {r['feasible']}, max residual {r['residual']:.1e}")
    print(f"roll {np.degrees(r['x'][3]):.2f} deg, pitch {np.degrees(r['x'][4]):.2f} deg, drag {r['drag']:.2f} N")
    print("rpm     ", np.round(r["rpm"]).astype(int))
    print("throttle", np.round(r["throttle"], 3))
    print(f"V {r['v_batt']:.2f} V, I {r['i_batt']:.1f} A, aero power {r['p_aero']:.0f} W, L/De {r['lde']:.2f}")


if __name__ == "__main__":
    main()
