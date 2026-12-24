"""Steady level-flight trim.  Run:  python -m solver.trim --speed 5"""
import argparse
import numpy as np
from scipy.optimize import least_squares
from sim import config, plant
from sim.controller import mixer_matrix


def motor_steady(c, throttle, v_batt, b_coeff):
    """Steady rotor speed and motor current for throttle, with load torque b w^2."""
    vm = np.clip(throttle, 0, 1) * v_batt
    a = c.RM * b_coeff / c.KT
    w = (-c.KE + np.sqrt(c.KE ** 2 + 4 * a * np.maximum(vm - c.RM * c.MOTOR_I_IDLE, 0))) / (2 * a)
    return w, np.maximum((vm - c.KE * w) / c.RM, 0)


def trim(c, speed, wind=(0.0, 0.0, 0.0), dod=None):
    """Solve attitude and 8 rotor speeds for zero acceleration flying north at `speed`."""
    dod = c.DOD_FULL if dod is None else dod
    wind = np.array(wind, dtype=float)
    vel = np.array([speed, 0.0, 0.0])
    alloc = np.linalg.pinv(mixer_matrix(c))

    def evaluate(z):
        x = np.r_[0, 0, -10, z[0], z[1], 0, vel, 0, 0, 0]
        thrust_cmd = alloc @ (np.array([z[2], z[3], z[4], z[5]]) * [c.MASS * c.GRAVITY, 10, 10, 1])
        omega = np.sqrt(np.maximum(thrust_cmd, 0.01) / c.HOVER_A)
        body = plant.rotation_matrix(*x[3:6]).T @ (vel - wind)
        mu2, lam = plant.rotor_inflow(c, body, np.zeros(3), omega)
        t, q = plant.rotor_loads(c, *plant.rotor_coefficients(c, mu2, lam), omega, c.RHO)
        torque = np.array([-np.sum(c.HUB_Y * t), np.sum(c.HUB_X * t), np.sum(c.ROTOR_DIR * q)])
        d = plant.derivative(c, x, t.sum(), torque, wind, c.RHO)
        return x, omega, t, q, np.r_[d[6:9], d[9:12]]

    old = c.BEMT_ITERS
    c.BEMT_ITERS = 25
    try:
        sol = least_squares(lambda z: evaluate(z)[4], [0, -0.01, 1, 0, 0, 0], xtol=1e-12, ftol=1e-12)
        x, omega, thrust, q, res = evaluate(sol.x)
    finally:
        c.BEMT_ITERS = old
    load = q + c.KT * c.MOTOR_I_IDLE
    i_motor = load / c.KT
    vm = c.KE * omega + c.RM * i_motor
    v = plant.pack_ocv(c, dod)
    for _ in range(50):                                  # battery sag fixed point
        current = np.sum(vm * i_motor / c.ETA_ESC) / v
        v = plant.pack_ocv(c, dod) - current * plant.pack_resistance(c)
    throttle = vm / v
    p_shaft = q * omega
    power = p_shaft.sum()
    return dict(speed=speed, x=x, omega=omega, rpm=omega * 30 / np.pi, thrust=thrust, torque=q,
                throttle=throttle, v_batt=v, i_batt=current, p_shaft=p_shaft, p_elec=vm * i_motor,
                p_aero=power, lde=c.MASS * c.GRAVITY * speed / power, residual=float(np.abs(res).max()),
                feasible=bool(np.abs(res).max() < 1e-4 and throttle.max() <= 1 and current <= c.BATT_I_MAX),
                drag=float(np.linalg.norm(plant.drag_body(
                    c, plant.rotation_matrix(*x[3:6]).T @ (vel - wind), c.RHO))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--speed", type=float, default=0.0)
    ap.add_argument("--aircraft", default=str(config.DEFAULT_AIRCRAFT))
    a = ap.parse_args()
    r = trim(config.load(a.aircraft), a.speed)
    print(f"speed {r['speed']} m/s, feasible {r['feasible']}, max residual {r['residual']:.1e}")
    print(f"roll {np.degrees(r['x'][3]):.2f} deg, pitch {np.degrees(r['x'][4]):.2f} deg, drag {r['drag']:.2f} N")
    print("rpm     ", np.round(r["rpm"]).astype(int))
    print("throttle", np.round(r["throttle"], 3))
    print(f"V {r['v_batt']:.2f} V, I {r['i_batt']:.1f} A, aero power {r['p_aero']:.0f} W, L/De {r['lde']:.2f}")


if __name__ == "__main__":
    main()
