"""Generate verification, performance, and mission-suite plots.

Run:
  python -m visualize.make_plots
  python -m visualize.make_plots --mission M5

Outputs to results/<timestamp>/...
"""
import argparse
import csv
from datetime import datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import freqs, welch
from sim import config, environment, inflow, missions, plant, rotor_fit
from sim.controller import gains_at, load_gains
from solver.trim import trim


# ---------------------------------------------------------------------------
# Task 1: Output Folder & Steady Motor Helper
# ---------------------------------------------------------------------------
def results_folder():
    folder = config.ROOT / "results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save(fig, path):
    for ax in fig.axes:
        if not getattr(ax, "_skip_grid", False):
            ax.grid(True, which="both", alpha=0.35)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _motor_steady(c, throttle, v_batt, b_coeff):
    """Steady rotor speed [rad/s] and motor current [A] at fixed throttle and voltage."""
    vm = np.clip(throttle, 0.0, 1.0) * v_batt
    a = c.RM * b_coeff / c.KT
    w = (-c.KE + np.sqrt(c.KE ** 2 + 4 * a * np.maximum(vm - c.RM * c.MOTOR_I_IDLE, 0.0))) / (2 * a)
    return w, np.maximum((vm - c.KE * w) / c.RM, 0.0)


# ---------------------------------------------------------------------------
# Task 2: Motor & Thrust-Stand Plots (Hover Point + a*w^2, b*w^2 Fit)
# ---------------------------------------------------------------------------
def motor_plots(c, out):
    """Plot RPM vs throttle and thrust/torque curves with hover point and (a, b) omega^2 fits."""
    fit = c.FIT
    hover = trim(c, 0.0)
    w_hov = float(hover["omega"].mean())
    rpm_hov = w_hov * 30.0 / np.pi
    t_hov = float(hover["thrust"].mean())
    q_hov = float(hover["torque"].mean())
    thr_hov = float(hover["throttle"].mean()) * 100.0

    _, stand_rpm, stand_t, stand_q = rotor_fit.read_stand(
        config.DEFAULT_AIRCRAFT.parent / c.STAND_CSV, c.STAND_THROTTLE_PCT
    )
    w_stand = stand_rpm * np.pi / 30.0
    a_fit = float(np.sum(stand_t * w_stand ** 2) / np.sum(w_stand ** 4))
    b_fit = float(np.sum(stand_q * w_stand ** 2) / np.sum(w_stand ** 4))

    throttle = np.linspace(0.2, 1.0, 81)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    for v in (c.V_FULL, c.V_NOM, c.V_AUTOLAND):
        w = [_motor_steady(c, d, v, c.HOVER_B[0])[0] for d in throttle]
        axs[0].plot(throttle * 100, np.array(w) * 30 / np.pi, label=f"{v:.1f} V")
    axs[0].plot(thr_hov, rpm_hov, "r*", ms=11, zorder=5, label=f"hover ({thr_hov:.0f}%, {rpm_hov:.0f} rpm)")
    axs[0].set(xlabel="throttle [%]", ylabel="rpm", title="Constant battery voltage")
    axs[0].legend(fontsize=8)

    rho_test = c.STAND_PRESSURE_PA / (287.05 * (c.STAND_TEMP_C + 273.15))
    rpm = np.linspace(0, stand_rpm.max() * 1.3, 100)
    w_grid = rpm * np.pi / 30.0
    ct, cp = rotor_fit.static_coeffs(c.CL0, c.CD0, c.THETA75, c.SIGMA, c.CLA, c.INDUCED_FACTOR)
    tip = w_grid * c.R
    for ax, model, quad_model, quad_lbl, y_hov, stand_y, name in (
        (axs[1], ct * rho_test * c.DISK_AREA * tip ** 2, a_fit * w_grid ** 2,
         f"a*w^2 (a={a_fit:.2e})", t_hov, stand_t, "thrust [N]"),
        (axs[2], cp * rho_test * c.DISK_AREA * c.R * tip ** 2, b_fit * w_grid ** 2,
         f"b*w^2 (b={b_fit:.2e})", q_hov, stand_q, "torque [Nm]"),
    ):
        ax.plot(rpm, model, label="BEMT fit")
        ax.plot(rpm, quad_model, "--", lw=1.2, label=quad_lbl)
        ax.plot(stand_rpm, stand_y, "ko", label="stand data")
        ax.plot(rpm_hov, y_hov, "r*", ms=11, zorder=5, label=f"hover ({rpm_hov:.0f} rpm)")
        ax.set(xlabel="rpm", ylabel=name,
               title=f"cl0={c.CL0:.3f}, cd0={c.CD0:.4f}, rms {fit['rms_pct']:.2f}%")
        ax.legend(fontsize=7.5)
    fig.suptitle(f"Motor & Rotor Model (field a={c.HOVER_A[0]:.2e}, b={c.HOVER_B[0]:.2e}) [hash {c.HASH}]")
    save(fig, out / "motor_prop.png")


# ---------------------------------------------------------------------------
# Task 3: Constant-Power Battery Discharge (Cruise, Hover, Max Climb)
# ---------------------------------------------------------------------------
def constant_power(c, power, dt=2.0):
    """Discharge at fixed battery power; solve throttle each step until cutoff/saturation."""
    dod, rows, t, cutoff = c.DOD_FULL, [], 0.0, False
    v = plant.pack_ocv(c, dod)
    v -= power / v * plant.pack_resistance(c)
    while not cutoff and t < 20000 and v > c.V_MIN:
        lo, hi = 0.0, 1.0
        for _ in range(30):
            d = 0.5 * (lo + hi)
            _, i_motor = _motor_steady(c, d, v, c.HOVER_B)
            p = np.sum(d * v * i_motor / c.ETA_ESC)
            lo, hi = (d, hi) if p < power else (lo, d)
        if abs(p - power) > 0.02 * power:
            break
        ocv = plant.pack_ocv(c, dod)
        current = power / v
        v = ocv - current * plant.pack_resistance(c)
        rows.append((t, dod, ocv, v, d, current))
        dod, _, cutoff = plant.battery_step(c, current, dod, False, dt)
        t += dt
    return np.array(rows).T


def _max_climb_trim(c):
    """Bisect maximum feasible vertical climb speed [0, 0, -vz]."""
    lo, hi = 0.0, 20.0
    for _ in range(15):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if trim(c, [0.0, 0.0, -mid])["feasible"] else (lo, mid)
    return trim(c, [0.0, 0.0, -lo])


def battery_plot(c, out, trim_rows=None):
    """Plot constant-power voltage vs DOD for cruise, hover (middle), and max climb."""
    rows = trim_rows if trim_rows is not None else _trim_sweep(c)
    hover = rows[0]
    cruise = max(rows, key=lambda r: r["lde"])
    climb = _max_climb_trim(c)

    powers = [
        (f"cruise {cruise['speed']:.0f} m/s", float(cruise["p_elec"].sum() / c.ETA_ESC)),
        ("hover", float(hover["p_elec"].sum() / c.ETA_ESC)),
        (f"max climb {-climb['vel'][2]:.1f} m/s", float(climb["p_elec"].sum() / c.ETA_ESC)),
    ]

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    for label, pwr in powers:
        t, dod, _, v, d, i = constant_power(c, pwr)
        t_min = t / 60.0
        line, = axs[0].plot(dod * 100, v, label=f"{label}: {pwr:.0f} W (max {t_min[-1]:.1f} min)")
        col = line.get_color()
        axs[1].plot(t_min, d, color=col)
        axs[2].plot(t_min, i, color=col)

        for mark_min, mk in ((5.0, "o"), (10.0, "s")):
            if t_min[-1] >= mark_min:
                idx = int(np.argmin(np.abs(t_min - mark_min)))
                axs[0].plot(dod[idx] * 100, v[idx], marker=mk, color=col, ms=6)
                axs[0].annotate(f"{int(mark_min)}m", (dod[idx] * 100, v[idx]),
                                textcoords="offset points", xytext=(3, 5), fontsize=7, color=col)
        axs[0].plot(dod[-1] * 100, v[-1], "^", color=col, ms=7)
        axs[0].annotate(f"{t_min[-1]:.1f}m", (dod[-1] * 100, v[-1]),
                        textcoords="offset points", xytext=(3, -10), fontsize=7, color=col)

    dod_grid = np.linspace(c.DOD_FULL, c.DOD_END, 200)
    axs[0].plot(dod_grid * 100, [plant.pack_ocv(c, x) for x in dod_grid], "k--", label="OCV")
    axs[0].axhline(c.V_AUTOLAND, color="orange", ls=":", label=f"autoland ({c.V_AUTOLAND:.1f} V)")
    axs[0].axhline(c.V_MIN, color="r", ls=":", label=f"cutoff ({c.V_MIN:.1f} V)")
    axs[0].set(xlabel="depth of discharge [%]", ylabel="voltage [V]",
               title="Constant-power discharge (o=5m, s=10m, ^=end)")
    axs[0].legend(fontsize=7)
    axs[1].set(xlabel="time [min]", ylabel="throttle", title="Throttle to hold power")
    axs[2].set(xlabel="time [min]", ylabel="battery current [A]")
    fig.suptitle(f"Battery Discharge: Cruise, Hover & Max Climb [hash {c.HASH}]")
    save(fig, out / "battery_constant_power.png")


# ---------------------------------------------------------------------------
# Task 4: Airframe Drag (Cruise Marked + W, W/2, W/4, W/6, W/8 L/D References)
# ---------------------------------------------------------------------------
def _trim_sweep(c):
    rows = []
    for v in np.arange(0.0, 30.5, 1.0):
        r = trim(c, float(v))
        if not r["feasible"]:
            break
        rows.append(r)
    return rows


def drag_plot(c, out, trim_rows=None):
    """Plot drag vs airspeed with and without wake CG drag, best-L/De cruise, and L/D lines."""
    rows = trim_rows if trim_rows is not None else _trim_sweep(c)
    cruise = max(rows, key=lambda r: r["lde"])
    v_cruise = cruise["speed"]
    weight = c.MASS * c.GRAVITY
    hover = rows[0]
    omega_hov, lam_hov = hover["omega"], hover["lam"]

    x_rows = [r for r in rows if r["speed"] <= 25.0]
    v_x = [r["speed"] for r in x_rows]
    d_x_wake = [r["drag"] for r in x_rows]
    d_x_nowake = [
        float(np.linalg.norm(plant.drag_body(c, plant.rotation_matrix(*r["x"][3:6]).T @ r["vel"], c.RHO)))
        for r in x_rows
    ]

    v = np.linspace(0, 25, 120)
    d_y_wake, d_y_nowake = [], []
    d_z_wake, d_z_nowake = [], []
    for s in v:
        dy0 = -plant.drag_body(c, [0.0, float(s), 0.0], c.RHO)[1]
        roll = float(np.arctan2(dy0, weight))
        bv_y = plant.rotation_matrix(roll, 0.0, 0.0).T @ np.array([0.0, float(s), 0.0])
        vw_y = inflow.offdisk_velocity(c, lam_hov, bv_y, np.zeros(3), omega_hov, np.zeros((1, 3)))[0]
        d_y_wake.append(float(np.linalg.norm(plant.drag_body(c, bv_y - vw_y, c.RHO))))
        d_y_nowake.append(float(np.linalg.norm(plant.drag_body(c, bv_y, c.RHO))))

        bv_z = np.array([0.0, 0.0, -float(s)])
        vw_z = inflow.offdisk_velocity(c, lam_hov, bv_z, np.zeros(3), omega_hov, np.zeros((1, 3)))[0]
        d_z_wake.append(float(np.linalg.norm(plant.drag_body(c, bv_z - vw_z, c.RHO))))
        d_z_nowake.append(float(np.linalg.norm(plant.drag_body(c, bv_z, c.RHO))))

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (name, vv, dw, dnw) in enumerate((
        ("x (forward)", v_x, d_x_wake, d_x_nowake),
        ("y (side)", v, d_y_wake, d_y_nowake),
        ("z (vertical)", v, d_z_wake, d_z_nowake),
    )):
        line, = ax.plot(vv, dw, label=f"{name}, A={c.DRAG_AREA[i]:.3f} m2")
        ax.plot(vv, dnw, "--", color=line.get_color())
    ax.plot([], [], "k--", label="without wake CG drag")

    for denom, lbl in ((1, "W"), (2, "W/2"), (4, "W/4"), (6, "W/6"), (8, "W/8")):
        y = weight / denom
        ax.axhline(y, color="0.5", ls=":", lw=0.9)
        ax.text(0.4, y + 3.0, f"{lbl} ({y:.0f} N, L/D={denom})", fontsize=7.5, color="0.35")

    ax.axvline(v_cruise, color="k", ls="--", lw=1.2,
               label=f"cruise best L/De = {cruise['lde']:.2f} @ {v_cruise:.0f} m/s")
    ax.plot(v_cruise, cruise["drag"], "r*", ms=10, zorder=5)
    ax.set(xlabel="air speed [m/s]", ylabel="drag [N]",
           title=f"Flat-plate drag (solid: with wake, dashed: no wake) & L/D [hash {c.HASH}]")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, out / "drag.png")


# ---------------------------------------------------------------------------
# Task 5: Dryden Turbulence Bode & 20 kt / 15% Headwind Time Simulation
# ---------------------------------------------------------------------------
def dryden_plots(c, out, agl=30.0, kts=20.0, intensity_pct=15.0):
    """Plot Dryden time history (20 kt headwind, 15% intensity), PSD, and Bode response."""
    headwind = kts * 0.514444
    steady_ned = np.array([-headwind, 0.0, 0.0])
    steady_30 = environment.steady_wind(steady_ned, agl, c.WIND_REF_HEIGHT_M, c.WIND_SHEAR_EXP, c.AGL_FLOOR_M)
    V = float(np.linalg.norm(steady_30))
    L, sig = environment.dryden_params(agl, intensity_pct, V, c.AGL_FLOOR_M)

    dt, n = c.DT, 100000
    wind = environment.Wind(steady_ned, intensity_pct, c.WIND_SEED, c.WIND_REF_HEIGHT_M, c.WIND_SHEAR_EXP, c.AGL_FLOOR_M)
    samples = np.array([wind.step(agl, [0.0, 0.0, 0.0], dt) - steady_30 for _ in range(n)])
    w = np.logspace(-2, 2, 300)
    fig, axs = plt.subplots(4, 3, figsize=(15, 14))
    for i, name in enumerate("uvw"):
        tau = L[i] / V
        if i == 0:
            b, a = [sig[i] * np.sqrt(2 * tau)], [tau, 1]
        else:
            k = sig[i] * np.sqrt(tau)
            b, a = [k * np.sqrt(3) * tau, k], [tau ** 2, 2 * tau, 1]
        _, H = freqs(b, a, w)
        axs[0, i].plot(np.arange(3000) * dt, samples[:3000, i])
        axs[0, i].set(title=f"gust {name}: theory std {sig[i]:.2f}, sample {samples[:, i].std():.2f} m/s",
                       xlabel="time [s]")
        f, psd = welch(samples[:, i], fs=1 / dt, nperseg=16384)
        axs[1, i].loglog(2 * np.pi * f[1:], psd[1:], label="sampled")
        axs[1, i].loglog(w, 2 * np.abs(H) ** 2, "k--", label="theory")
        axs[1, i].set(xlabel="rad/s", ylabel="PSD [(m/s)^2/Hz]", xlim=(1e-2, 1e2))
        axs[1, i].legend(fontsize=7)
        axs[2, i].semilogx(w, 20 * np.log10(np.abs(H)))
        axs[2, i].set(xlabel="rad/s", ylabel="Bode gain [dB]")
        axs[3, i].semilogx(w, np.degrees(np.angle(H)))
        axs[3, i].set(xlabel="rad/s", ylabel="Bode phase [deg]")
    fig.suptitle(f"Dryden {kts:.0f} kt headwind, {intensity_pct:.0f}% intensity @ {agl:.0f} m AGL [hash {c.HASH}]")
    save(fig, out / "dryden.png")


# ---------------------------------------------------------------------------
# Task 6: Trim Sweep Plots (Hover & Best-L/De Cruise Marked)
# ---------------------------------------------------------------------------
def trim_plots(c, out, trim_rows=None):
    """Plot feasible level-flight trim sweep with hover and cruise points highlighted."""
    rows = trim_rows if trim_rows is not None else _trim_sweep(c)
    get = lambda k: np.array([r[k] for r in rows])
    v = get("speed")
    cruise = max(rows, key=lambda r: r["lde"])
    hover = rows[0]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(v, get("lde"), "b", label="L/De")
    ax.plot(hover["speed"], hover["lde"], "go", ms=8, label=f"hover ({hover['p_aero']:.0f} W)")
    ax.plot(cruise["speed"], cruise["lde"], "b*", ms=12, label=f"cruise ({cruise['speed']:.0f} m/s, L/De={cruise['lde']:.2f})")
    ax.set(xlabel="velocity in x [m/s]", ylabel="L/De = W V / P",
           title=f"Performance Check: Hover & Cruise [hash {c.HASH}]")
    ax.yaxis.label.set_color("b")
    right = ax.twinx()
    right._skip_grid = True
    right.plot(v, get("p_aero"), "r", label="aero power")
    right.plot(cruise["speed"], cruise["p_aero"], "r*", ms=10)
    right.set_ylabel("aerodynamic (rotor shaft) power [W]", color="r")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, out / "performance_lde_power.png")

    x = np.array([r["x"] for r in rows])
    panels = [
        (x[:, :3], "position [m]"), (x[:, 6:9], "velocity [m/s]"),
        (np.degrees(x[:, 3:6]), "Euler [deg]"), (np.degrees(x[:, 9:]), "rates [deg/s]"),
        (get("rpm"), "rpm per motor"), (get("throttle"), "throttle per motor"),
        (get("v_batt"), "battery voltage [V]"), (get("i_batt"), "battery current [A]"),
        (get("p_elec"), "electrical power / motor [W]"), (get("p_elec").sum(1), "total motor power [W]"),
    ]
    fig, axs = plt.subplots(5, 2, figsize=(13, 15), sharex=True)
    for ax, (data, name) in zip(axs.ravel(), panels):
        ax.plot(v, data)
        ax.axvline(hover["speed"], color="g", ls=":", lw=1.0)
        ax.axvline(cruise["speed"], color="k", ls="--", lw=1.0)
        ax.set_ylabel(name)
    axs[0, 0].set_title(f"green = hover (0 m/s), dashed = cruise ({cruise['speed']:.0f} m/s)")
    for ax in axs[-1]:
        ax.set_xlabel("trim speed [m/s]")
    fig.suptitle(f"Trim Sweep [hash {c.HASH}]")
    save(fig, out / "trim_sweep.png")


# ---------------------------------------------------------------------------
# Task 7: Mission Suite Telemetry Plots (All Commanded States) & CSV Summary
# ---------------------------------------------------------------------------
def history_figure(log, path, title):
    """Save 5x2 standard flight telemetry figure showing all commanded states as dashed lines."""
    t, x = log["t"], log["x"]
    fig, axs = plt.subplots(5, 2, figsize=(14, 15), sharex=True)
    for ax, data, labels, name in (
        (axs[0, 0], x[:, 0:3], ["north", "east", "down"], "position [m]"),
        (axs[0, 1], x[:, 6:9], ["vN", "vE", "vD"], "velocity [m/s]"),
        (axs[1, 0], np.degrees(x[:, 3:6]), ["roll", "pitch", "yaw"], "Euler angles [deg]"),
        (axs[1, 1], np.degrees(x[:, 9:12]), ["p", "q", "r"], "body rates [deg/s]"),
        (axs[2, 0], log["rpm"], [f"M{i + 1}" for i in range(8)], "rpm"),
        (axs[2, 1], log["throttle"], None, "throttle"),
        (axs[4, 0], log["p_elec"], None, "motor electrical power [W]"),
    ):
        lines = ax.plot(t, data, lw=1)
        ax.set_ylabel(name)
        if labels:
            ax.legend(lines, labels, fontsize=7, ncol=4)

    if "cmd" in log:
        cmd = log["cmd"]
        # Commanded N, E, D position
        for col, c_line in enumerate(("C0", "C1", "C2")):
            axs[0, 0].plot(t, cmd[:, col], "--", color=c_line, lw=1.0, alpha=0.8)
        # Commanded vN, vE velocity
        for col, c_line in enumerate(("C0", "C1")):
            axs[0, 1].plot(t, cmd[:, 3 + col], "--", color=c_line, lw=1.0, alpha=0.8)
        # Commanded roll/pitch (from tilt_cmd) and yaw (from cmd[:, 5])
        if "tilt_cmd" in log:
            axs[1, 0].plot(t, np.degrees(log["tilt_cmd"][:, 0]), "--", color="C0", lw=1.0, alpha=0.8)
            axs[1, 0].plot(t, np.degrees(log["tilt_cmd"][:, 1]), "--", color="C1", lw=1.0, alpha=0.8)
        yaw_cmd = (np.degrees(cmd[:, 5]) + 180.0) % 360.0 - 180.0
        axs[1, 0].plot(t, yaw_cmd, "--", color="C2", lw=1.1, alpha=0.85, label="cmd (dashed)")
        axs[1, 0].legend(fontsize=7, ncol=4)

    axs[3, 0].plot(t, log["v_batt"])
    axs[3, 0].set_ylabel("battery voltage [V]")
    axs[3, 1].plot(t, log["i_batt"])
    axs[3, 1].set_ylabel("battery current [A]")

    dt = float(t[1] - t[0]) if len(t) > 1 else 0.01
    p_elec_tot = log["p_elec"].sum(1)
    p_shaft_tot = log["p_shaft"].sum(1)
    p_batt = log["v_batt"] * log["i_batt"]
    e_elec = float(np.sum(p_elec_tot) * dt / 3600.0)
    e_shaft = float(np.sum(p_shaft_tot) * dt / 3600.0)
    e_batt = float(np.sum(p_batt) * dt / 3600.0)
    axs[4, 1].plot(t, p_elec_tot, label=f"motors, electrical ({e_elec:.1f} Wh)")
    axs[4, 1].plot(t, p_shaft_tot, label=f"rotors, shaft ({e_shaft:.1f} Wh)")
    axs[4, 1].plot(t, p_batt, label=f"battery ({e_batt:.1f} Wh)")
    axs[4, 1].set_ylabel("total power [W]")
    axs[4, 1].legend(fontsize=7)
    for ax in axs[-1]:
        ax.set_xlabel("time [s]")
    fig.suptitle(title)
    save(fig, path)


def mission_plots(c, gains, out, mission_names=None):
    """Run selected missions (or M1-M15), save PNG plots, and write clean Excel CSV summary."""
    g = gains_at(gains, c.ALPHA)
    names = list(mission_names) if mission_names else list(missions.MISSIONS)

    with open(out / "missions_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "mission", "name", "result", "failed_checks",
            "pos_err_m", "pos_tol", "vel_err_mps", "vel_tol",
            "att_err_deg", "att_tol", "rate_err_dps", "rate_tol", "extra_info",
        ])
        for name in names:
            log = missions.run(c, g, name, intensity_pct=0.0 if name != "M13" else None)
            chk = missions.check(c, name, log)
            pos_e, vel_e, att_e, rate_e = missions.state_errors(name, log)
            pos_tol, vel_tol, att_tol, rate_tol = missions.error_tolerances(name)
            extra = missions.metrics(c, name, log)
            failed = [k for k, ok in chk.items() if not ok]
            res = "FAIL" if failed else "PASS"
            extra_str = " | ".join(f"{k}={v:.3f}" for k, v in extra.items())

            writer.writerow([
                name, missions.MISSIONS[name]["name"], res, " ".join(failed),
                f"{pos_e:.4f}", pos_tol, f"{vel_e:.4f}", vel_tol,
                f"{att_e:.4f}", att_tol, f"{rate_e:.4f}", rate_tol, extra_str,
            ])

            if name == "M13":
                history_figure(
                    log, out / "mission_M13.png",
                    f"M13: {missions.MISSIONS[name]['name']} (hub + CG turbulence) [hash {c.HASH}]",
                )
                log_cg = missions.run(c, g, "M13", per_hub_wind=False)
                history_figure(
                    log_cg, out / "mission_M13_cg_turbulence.png",
                    f"M13: {missions.MISSIONS[name]['name']} (CG-only turbulence) [hash {c.HASH}]",
                )
            elif name == "M14":
                log_bemt = missions.run(
                    c, g, "M14", intensity_pct=0.0,
                    rotor_model="bemt", wake_interaction=False, wake_cg_drag=False,
                )
                history_figure(
                    log_bemt, out / "mission_M14_bemt.png",
                    f"M14: {missions.MISSIONS[name]['name']} (BEMT) [hash {c.HASH}]",
                )
                log_di = missions.run(
                    c, g, "M14", intensity_pct=0.0,
                    rotor_model="dynamic_inflow", dynamic_inflow=True,
                    wake_interaction=False, wake_cg_drag=False,
                )
                history_figure(
                    log_di, out / "mission_M14_dynamic_inflow.png",
                    f"M14: {missions.MISSIONS[name]['name']} (dynamic inflow) [hash {c.HASH}]",
                )
                history_figure(
                    log, out / "mission_M14.png",
                    f"M14: {missions.MISSIONS[name]['name']} (dynamic inflow + wake) [hash {c.HASH}]",
                )
            else:
                history_figure(log, out / f"mission_{name}.png",
                               f"{name}: {missions.MISSIONS[name]['name']} [hash {c.HASH}]")

            fail_tag = f" [{' '.join(failed)}]" if failed else ""
            print(f"{name:4s} {res:4s}{fail_tag}  {extra_str}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--aircraft", default=str(config.DEFAULT_AIRCRAFT))
    ap.add_argument("--mission", nargs="*", help="Optional mission IDs (e.g. M1 M5); omits static plots if set")
    a = ap.parse_args()
    c = config.load(a.aircraft)
    gains = load_gains(config.ROOT / "gains" / f"{c.NAME}.json", c)
    out = results_folder()
    if not a.mission:
        trim_rows = _trim_sweep(c)
        motor_plots(c, out)
        battery_plot(c, out, trim_rows)
        drag_plot(c, out, trim_rows)
        dryden_plots(c, out)
        trim_plots(c, out, trim_rows)
    mission_plots(c, gains, out, a.mission)
    print("saved to", out)


if __name__ == "__main__":
    main()
