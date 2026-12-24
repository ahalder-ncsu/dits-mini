"""Run every check and save plots.  Run:  python -m visualize.make_plots
Output: results/<date_time>/..."""
import argparse
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import freqs, welch
from sim import config, environment, missions, plant, rotor_fit
from sim.controller import load_gains, gains_at
from solver.trim import trim, motor_steady


def results_folder():
    folder = config.ROOT / "results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def history_figure(log, path, title):
    """The standard set: pos, vel, euler, rates, rpm, throttle, battery, per-motor and total power."""
    t, x = log["t"], log["x"]
    fig, axs = plt.subplots(5, 2, figsize=(14, 15), sharex=True)
    for ax, data, labels, name in (
            (axs[0, 0], x[:, 0:3], ["north", "east", "down"], "position [m]"),
            (axs[0, 1], x[:, 6:9], ["vN", "vE", "vD"], "velocity [m/s]"),
            (axs[1, 0], np.degrees(x[:, 3:6]), ["roll", "pitch", "yaw"], "Euler angles [deg]"),
            (axs[1, 1], np.degrees(x[:, 9:12]), ["p", "q", "r"], "body rates [deg/s]"),
            (axs[2, 0], log["rpm"], [f"M{i + 1}" for i in range(8)], "rpm"),
            (axs[2, 1], log["throttle"], None, "throttle"),
            (axs[4, 0], log["p_elec"], None, "motor electrical power [W]")):
        lines = ax.plot(t, data, lw=1)
        ax.set_ylabel(name)
        if labels:
            ax.legend(lines, labels, fontsize=7, ncol=4)
    if "cmd" in log:
        axs[0, 0].plot(t, log["cmd"][:, 0:3], "k:", lw=0.8)
    axs[3, 0].plot(t, log["v_batt"])
    axs[3, 0].set_ylabel("battery voltage [V]")
    axs[3, 1].plot(t, log["i_batt"])
    axs[3, 1].set_ylabel("battery current [A]")
    axs[4, 1].plot(t, log["p_elec"].sum(1), label="motors, electrical")
    axs[4, 1].plot(t, log["p_shaft"].sum(1), label="rotors, shaft")
    axs[4, 1].plot(t, log["v_batt"] * log["i_batt"], label="battery")
    axs[4, 1].set_ylabel("total power [W]")
    axs[4, 1].legend(fontsize=7)
    for ax in axs[-1]:
        ax.set_xlabel("time [s]")
    fig.suptitle(title)
    save(fig, path)


def motor_plots(c, out):
    fit = c.FIT
    throttle = np.linspace(0.2, 1.0, 81)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    for v in (c.V_FULL, c.V_NOM, 36.0):
        w = [motor_steady(c, d, v, c.HOVER_B[0])[0] for d in throttle]
        axs[0].plot(throttle * 100, np.array(w) * 30 / np.pi, label=f"{v:.1f} V")
    axs[0].set(xlabel="throttle [%]", ylabel="rpm", title="Constant battery voltage")
    axs[0].legend()
    rho_test = c.STAND_PRESSURE_PA / (287.05 * (c.STAND_TEMP_C + 273.15))
    rpm = np.linspace(0, fit["rpm"].max() * 1.3, 100)
    ct, cp = rotor_fit.static_coeffs(c.CL0, c.CD0, c.THETA75, c.SIGMA, c.CLA, c.INDUCED_FACTOR)
    tip = rpm * np.pi / 30 * c.R
    for ax, model, data, name in ((axs[1], ct * rho_test * c.DISK_AREA * tip ** 2, fit["thrust"], "thrust [N]"),
                                  (axs[2], cp * rho_test * c.DISK_AREA * c.R * tip ** 2, fit["torque"], "torque [Nm]")):
        ax.plot(rpm, model, label="fitted model")
        ax.plot(fit["rpm"], data, "ko", label="STAND-IN data" if c.STAND_IS_PLACEHOLDER else "stand data")
        ax.set(xlabel="rpm", ylabel=name, title=f"cl0={c.CL0:.3f}, cd0={c.CD0:.4f}, rms {fit['rms_pct']:.2f}%")
        ax.legend()
    save(fig, out / "motor_prop.png")


def constant_power(c, power, dt=2.0):
    """Discharge at fixed battery power: throttle is re-solved every step."""
    dod, rows, t, cutoff = c.DOD_FULL, [], 0.0, False
    v = plant.pack_ocv(c, dod)
    v -= power / v * plant.pack_resistance(c)                # start already loaded
    while not cutoff and t < 20000 and v > c.V_MIN:
        lo, hi = 0.0, 1.0
        for _ in range(30):
            d = 0.5 * (lo + hi)
            _, i_motor = motor_steady(c, d, v, c.HOVER_B)
            p = np.sum(d * v * i_motor / c.ETA_ESC)
            lo, hi = (d, hi) if p < power else (lo, d)
        if abs(p - power) > 0.02 * power:
            break                                          # throttle saturated
        ocv = plant.pack_ocv(c, dod)
        current = power / v
        v = ocv - current * plant.pack_resistance(c)
        rows.append((t, dod, ocv, v, d, current))
        dod, _, cutoff = plant.battery_step(c, current, dod, False, dt)
        t += dt
    return np.array(rows).T


def battery_plot(c, out):
    hover = trim(c, 0.0)
    base = float(hover["p_elec"].sum() / c.ETA_ESC)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    for k in (1.0, 1.3, 1.6):
        t, dod, ocv, v, d, i = constant_power(c, k * base)
        line, = axs[0].plot(dod * 100, v, label=f"terminal, {k * base:.0f} W")
        axs[1].plot(t / 60, d, color=line.get_color())
        axs[2].plot(t / 60, i, color=line.get_color())
    dod = np.linspace(c.DOD_FULL, c.DOD_END, 200)
    axs[0].plot(dod * 100, [plant.pack_ocv(c, x) for x in dod], "k--", label="OCV")
    axs[0].axhline(c.V_MIN, color="r", ls=":", label="cutoff")
    axs[0].set(xlabel="depth of discharge [%]", ylabel="voltage [V]", title="Constant power discharge")
    axs[0].legend(fontsize=8)
    axs[1].set(xlabel="time [min]", ylabel="throttle", title="Throttle needed to hold power")
    axs[2].set(xlabel="time [min]", ylabel="battery current [A]")
    save(fig, out / "battery_constant_power.png")


def drag_plot(c, out):
    v = np.linspace(0, 20, 100)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, name in enumerate(("x (forward)", "y (side)", "z (vertical)")):
        ax.plot(v, [-plant.drag_body(c, np.eye(3)[i] * s, c.RHO)[i] for s in v],
                label=f"{name}, A={c.DRAG_AREA[i]:.3f} m2")
    ax.set(xlabel="air speed [m/s]", ylabel="drag [N]", title="Flat-plate drag")
    ax.legend()
    save(fig, out / "drag.png")


def dryden_plots(c, out, agl=30.0, speed=10.0, level="moderate"):
    L, sig = environment.dryden_params(agl, level)
    dt, n = c.DT, 200000
    wind = environment.Wind([0, 0, 0], level, seed=c.WIND_SEED)
    # fly north through still mean air, so gust u,v,w map to N,E,D
    g = np.array([wind.step(agl, [speed, 0, 0], dt) for _ in range(n)])
    w = np.logspace(-2, 2, 300)
    fig, axs = plt.subplots(4, 3, figsize=(15, 14))
    for i, name in enumerate("uvw"):
        tau = L[i] / speed
        if i == 0:
            b, a = [sig[i] * np.sqrt(2 * tau)], [tau, 1]
        else:
            k = sig[i] * np.sqrt(tau)
            b, a = [k * np.sqrt(3) * tau, k], [tau ** 2, 2 * tau, 1]
        _, H = freqs(b, a, w)
        axs[0, i].plot(np.arange(6000) * dt, g[:6000, i])
        axs[0, i].set(title=f"gust {name}: sigma {sig[i]:.2f}, sampled {g[:, i].std():.2f} m/s", xlabel="time [s]")
        f, psd = welch(g[:, i], fs=1 / dt, nperseg=16384)
        axs[1, i].loglog(2 * np.pi * f[1:], psd[1:], label="sampled")
        axs[1, i].loglog(w, 2 * np.abs(H) ** 2, "k--", label="theory")   # one-sided, per Hz
        axs[1, i].set(xlabel="rad/s", ylabel="PSD [(m/s)^2/Hz]", xlim=(1e-2, 1e2))
        axs[1, i].legend(fontsize=7)
        axs[2, i].semilogx(w, 20 * np.log10(np.abs(H)))
        axs[2, i].set(xlabel="rad/s", ylabel="filter gain [dB]")
        axs[3, i].semilogx(w, np.degrees(np.angle(H)))
        axs[3, i].set(xlabel="rad/s", ylabel="filter phase [deg]")
    fig.suptitle(f"Dryden {level}, {agl} m above ground, {speed} m/s")
    save(fig, out / "dryden.png")


def trim_plots(c, out):
    rows = []
    for v in np.arange(0, 30.5, 1.0):
        r = trim(c, float(v))
        if not r["feasible"]:
            break
        rows.append(r)
    get = lambda k: np.array([r[k] for r in rows])
    v = get("speed")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(v, get("lde"), "b", label="L/De")
    ax.set(xlabel="velocity in x [m/s]", ylabel="L/De = W V / P", title="Performance check")
    ax.yaxis.label.set_color("b")
    right = ax.twinx()
    right.plot(v, get("p_aero"), "r")
    right.set_ylabel("aerodynamic (rotor shaft) power [W]", color="r")
    save(fig, out / "performance_lde_power.png")

    x = np.array([r["x"] for r in rows])
    panels = [(x[:, :3], "position (trim point) [m]"), (x[:, 6:9], "velocity [m/s]"),
              (np.degrees(x[:, 3:6]), "Euler [deg]"), (np.degrees(x[:, 9:]), "rates [deg/s]"),
              (get("rpm"), "rpm per motor"), (get("throttle"), "throttle per motor"),
              (get("v_batt"), "battery voltage [V]"), (get("i_batt"), "battery current [A]"),
              (get("p_elec"), "electrical power per motor [W]"), (get("p_elec").sum(1), "total motor power [W]")]
    fig, axs = plt.subplots(5, 2, figsize=(13, 15), sharex=True)
    for ax, (data, name) in zip(axs.ravel(), panels):
        ax.plot(v, data)
        ax.set_ylabel(name)
    for ax in axs[-1]:
        ax.set_xlabel("trim speed [m/s]")
    save(fig, out / "trim_sweep.png")


def mission_plots(c, gains, out):
    g = gains_at(gains, c.ALPHA)
    lines = ["mission,result,failed_checks"]
    for name in missions.MISSIONS:
        log = missions.run(c, g, name, level="off", steady=[0, 0, 0])
        failed = [k for k, ok in missions.check(c, name, log).items() if not ok]
        lines.append(f"{name},{'FAIL' if failed else 'PASS'},{' '.join(failed)}")
        history_figure(log, out / f"mission_{name}.png", name)
        np.savez_compressed(out / f"mission_{name}.npz", **log)
    (out / "missions_summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--aircraft", default=str(config.DEFAULT_AIRCRAFT))
    a = ap.parse_args()
    c = config.load(a.aircraft)
    gains = load_gains(config.ROOT / "gains" / f"{c.NAME}.json", c)
    out = results_folder()
    for f in (motor_plots, battery_plot, drag_plot, dryden_plots, trim_plots):
        f(c, out)
        print("done", f.__name__)
    mission_plots(c, gains, out)
    print("saved to", out)


if __name__ == "__main__":
    main()
