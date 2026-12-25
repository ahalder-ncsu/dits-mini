"""Live 3D browser simulator and flight telemetry dashboard.

Run:  python -m visualize.simulate
Then open http://localhost:8080
"""
import argparse
import copy
import time
from collections import deque
import numpy as np
import viser.uplot as uplot
from sim import config, missions, plant
from sim.controller import Controller, gains_at, load_gains
from sim.environment import Wind
from visualize.input_devices import Inputs
from visualize.viewer_keys import start_server

KT_TO_MPS = 0.514444
FPS = 60                     # Scene updates sent to the browser
PANEL_HZ = 5                 # Telemetry text, bars, plot, and trail rate (kept low to avoid UI stutter)
GRID_STEP = 5.0              # Ground grid snaps in whole sections [m]
DOUBLE_CLICK_S = 0.4
STICK_LEAD_LIMIT = 2.0       # Max distance manual setpoint leads aircraft [m]


# ---------------------------------------------------------------------------
# Task 1: Coordinate Conversions & 3D Aircraft Geometry Helpers
# ---------------------------------------------------------------------------
def quat(roll, pitch, yaw):
    """Convert NED Euler angles [rad] to Viser quaternion (z-up, body x-fwd y-left)."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (w, x, -y, -z)


def to_view(ned):
    """Convert NED [N, E, D] coordinates to Viser [x, y, z-up]."""
    return np.array([ned[0], -ned[1], -ned[2]])


def blend(a, b, f):
    """Interpolate physics states between ticks with shortest-way angle wrapping."""
    d = b - a
    d[3:6] = (d[3:6] + np.pi) % (2 * np.pi) - np.pi
    return a + f * d


def build_drone(server, c):
    """Build 3D fuselage, arms, rotor disks, and spinning blades from aircraft config."""
    scene = server.scene
    body = scene.add_frame("/drone", show_axes=False)
    scene.add_box("/drone/fuselage", (60, 60, 70), (c.FUSELAGE_LENGTH, c.FUSELAGE_WIDTH, c.FUSELAGE_HEIGHT))
    scene.add_box("/drone/nose", (240, 200, 0), (0.08, 0.08, 0.04), position=(c.FUSELAGE_LENGTH / 2, 0, 0.1))
    blades = []
    for i in range(c.N):
        hub = np.array([c.HUB_X[i], -c.HUB_Y[i], c.FUSELAGE_HEIGHT / 2])
        color = (40, 120, 220) if c.ROTOR_DIR[i] > 0 else (220, 80, 60)
        root = np.array([np.clip(hub[0], -c.FUSELAGE_LENGTH / 2, c.FUSELAGE_LENGTH / 2), 0, hub[2]])
        scene.add_line_segments(f"/drone/arm{i}", np.array([[root, hub]]), (30, 30, 30), thickness=0.025)
        scene.add_cylinder(f"/drone/disk{i}", c.R, 0.004, color, opacity=0.18, position=tuple(hub))
        blade = scene.add_frame(f"/drone/rotor{i}", show_axes=False, position=tuple(hub))
        scene.add_box(f"/drone/rotor{i}/blade", color, (2 * c.R, c.CHORD, 0.008))
        blades.append(blade)
    return body, blades


def bars(title, values, top, fmt):
    """Render compact HTML bar gauges for per-motor RPM and throttle."""
    rows = "".join(
        f"<div style='display:flex;gap:6px;align-items:center'><span style='width:26px'>M{i + 1}</span>"
        f"<div style='flex:1;background:#8883'><div style='width:{min(100, 100 * v / top):.0f}%;height:8px;"
        f"background:#2a7de1'></div></div><span style='width:44px;text-align:right'>{fmt.format(v)}</span></div>"
        for i, v in enumerate(values)
    )
    return f"<div style='padding:0 12px;font:11px monospace'><b>{title}</b>{rows}</div>"


# ---------------------------------------------------------------------------
# Task 2: Live Simulator App (Scene, GUI Sliders, 100 Hz Loop, 60 Hz Render)
# ---------------------------------------------------------------------------
class App:
    def __init__(self, c, gains, port):
        self.c, self.gains = c, gains
        self.server = start_server(port)
        self.inputs = Inputs()
        self.build_scene()
        self.build_gui()
        self.reset()

    # ---- Scene setup ------------------------------------------------------
    def build_scene(self):
        s = self.server.scene
        s.set_up_direction("+z")
        s.configure_default_lights(cast_shadow=False)
        self.world = s.add_frame("/world", show_axes=False)
        self.grid = s.add_grid("/world/ground", width=100, height=100, cell_size=1.0,
                               section_size=GRID_STEP, infinite_grid=True, fade_distance=80.0)
        self.body, self.blades = build_drone(self.server, self.c)
        self.target = s.add_box("/world/target", (40, 200, 90), (0.15, 0.15, 0.15), opacity=0.6)
        self.trail = deque(maxlen=150)
        self.trail_handle = None
        self.wind_arrow = None
        self.server.on_client_connect(lambda client: self.place_camera(client))
        self.last_click = {}
        s.on_click()(self.clicked)

    def clicked(self, event):
        """Double-click viewport to snap back to default chase camera."""
        now = time.perf_counter()
        if now - self.last_click.get(event.client_id, 0.0) < DOUBLE_CLICK_S:
            self.chase.value = True
            self.place_camera(event.client)
            now = 0.0
        self.last_click[event.client_id] = now

    def place_camera(self, client):
        client.camera.position = (-4.5, 0.0, 2.0)
        client.camera.look_at = (0.0, 0.0, 0.0)

    # ---- Dashboard GUI controls ------------------------------------------
    def build_gui(self):
        g = self.server.gui
        g0 = gains_at(self.gains, self.c.ALPHA)

        left = g.add_panel()
        with left.add_tab("Flight"):
            self.stats = g.add_html("")
            self.rpm_bars = g.add_html("")
            self.thr_bars = g.add_html("")
            self.plot_data = deque(maxlen=100)           # 20 s window at 5 Hz
            empty = tuple(np.zeros(2) for _ in range(4))
            self.euler_plot = g.add_uplot(
                empty,
                (
                    uplot.Series(label="t"),
                    uplot.Series(label="roll", stroke="red", width=1.5),
                    uplot.Series(label="pitch", stroke="green", width=1.5),
                    uplot.Series(label="yaw", stroke="blue", width=1.5),
                ),
                title="Euler angles [deg]",
                scales={"x": uplot.Scale(time=False)},
                aspect=1.6,
            )
        left.float(x=10, y=10, width=320)

        g.add_markdown(
            "**Keys** W/S forward/back, A/D left/right, up/down climb, left/right yaw, "
            "space arm, R reset\n\n**Pad** right stick move, left stick climb/yaw, A arm, B reset\n\n"
            + "; ".join(self.inputs.status)
        )
        with g.add_folder("Flight computer"):
            self.mode = g.add_dropdown("Mode", ("manual",) + tuple(missions.MISSIONS))
            self.arm_button = g.add_button("Arm / disarm (space)")
            self.pause_button = g.add_button("Pause", color="blue")
            self.reset_button = g.add_button("Reset (R)")
            self.alpha = g.add_slider("Alpha", 0.0, 1.0, 0.05, float(self.c.ALPHA))
            self.autoland_v = g.add_slider("Autoland pack V", round(float(self.c.V_MIN), 1),
                                           round(float(self.c.V_NOM), 1), 0.2, float(self.c.V_AUTOLAND))
            self.xy_speed = g.add_slider("XY max speed m/s", 0.5, 20.0, 0.5, float(self.c.PILOT_SPEED))
            self.z_speed = g.add_slider("Z max speed m/s", 0.5, 5.0, 0.25, round(float(g0["PILOT_CLIMB_SPEED"]), 2))
            self.yaw_rate = g.add_slider("Yaw rate max deg/s", 5.0, 60.0, 5.0,
                                         min(60.0, round(float(np.degrees(g0["YAW_RATE_MAX"])), 1)))
            self.chase = g.add_checkbox("Chase camera", True)

        with g.add_folder("Environment"):
            self.wind_n = g.add_slider("Wind north kts", -25.0, 25.0, 0.5,
                                       round(float(self.c.WIND_STEADY_NED[0] / KT_TO_MPS), 1))
            self.wind_e = g.add_slider("Wind east kts", -25.0, 25.0, 0.5,
                                       round(float(self.c.WIND_STEADY_NED[1] / KT_TO_MPS), 1))
            self.wind_d = g.add_slider("Wind down kts", -10.0, 10.0, 0.5,
                                       round(float(self.c.WIND_STEADY_NED[2] / KT_TO_MPS), 1))
            self.turb_pct = g.add_slider("Turbulence %", 0.0, 30.0, 1.0, float(self.c.TURBULENCE_PCT))

        self.paused = False
        self.server.gui.main_panel.dock_right()
        self.chase.on_update(lambda _: [self.place_camera(cl) for cl in self.server.get_clients().values()])
        self.arm_button.on_click(lambda _: self.inputs.events.append("arm"))
        self.pause_button.on_click(lambda _: self._toggle_pause())
        self.reset_button.on_click(lambda _: self.inputs.events.append("reset"))
        self.mode.on_update(lambda _: self.inputs.events.append("reset"))
        self.alpha.on_update(lambda _: self._on_alpha_change())

    def _toggle_pause(self):
        self.paused = not self.paused
        self.pause_button.label = "Paused" if self.paused else "Pause"
        self.pause_button.color = "gray" if self.paused else "blue"

    def _on_alpha_change(self):
        """Update gains when Alpha changes and refresh dependent climb/yaw slider defaults."""
        g_new = gains_at(self.gains, self.alpha.value)
        self.ctrl.g = g_new
        self.z_speed.value = round(float(g_new["PILOT_CLIMB_SPEED"]), 2)
        self.yaw_rate.value = min(60.0, round(float(np.degrees(g_new["YAW_RATE_MAX"])), 1))

    def _apply_live_limits(self):
        """Push dashboard slider limits into runtime config & flight computer."""
        self.c_run.PILOT_SPEED = float(self.xy_speed.value)
        self.ctrl.autoland_v = float(self.autoland_v.value)
        self.ctrl.g["PILOT_CLIMB_SPEED"] = float(self.z_speed.value)
        self.ctrl.g["YAW_RATE_MAX"] = float(np.radians(self.yaw_rate.value))

    # ---- Simulation reset & step -----------------------------------------
    def reset(self):
        name = self.mode.value
        self.c_run = copy.copy(self.c)
        self.c_run.ESC_SCALE = np.array(self.c.ESC_SCALE, dtype=float).copy()

        ground = name == "manual" or bool(missions.MISSIONS[name].get("ground_start"))
        x = np.zeros(12)
        if not ground:
            x[2] = -10.0
        self.state = plant.initial_state(
            self.c_run, x=x,
            omega=None if ground else missions.hover_omega(self.c_run),
            dod=self.c_run.DOD_FULL,
        )
        self.ctrl = Controller(self.c_run, gains_at(self.gains, self.alpha.value))
        self._apply_live_limits()

        if name != "manual" and "wind_steady" in missions.MISSIONS[name]:
            ws = missions.MISSIONS[name]["wind_steady"]
            self.wind_n.value = round(float(ws[0] / KT_TO_MPS), 1)
            self.wind_e.value = round(float(ws[1] / KT_TO_MPS), 1)
            self.wind_d.value = round(float(ws[2] / KT_TO_MPS), 1)
            self.turb_pct.value = float(missions.MISSIONS[name].get("wind_intensity_pct", 0.0))

        self.wind = Wind(
            [self.wind_n.value * KT_TO_MPS, self.wind_e.value * KT_TO_MPS, self.wind_d.value * KT_TO_MPS],
            self.turb_pct.value, self.c_run.WIND_SEED,
            self.c_run.WIND_REF_HEIGHT_M, self.c_run.WIND_SHEAR_EXP, self.c_run.AGL_FLOOR_M,
        )
        self.rng = np.random.default_rng(missions.MISSIONS.get(name, {}).get("noise_seed", 0))
        self.armed = name != "manual"
        self.cmd = np.array([0.0, 0.0, x[2], 0.0, 0.0, 0.0])
        self.k, self.info = 0, None
        self.prev_x = self.state.x.copy()
        self.trail.clear()
        self.plot_data.clear()

    def manual_command(self, stick):
        c, x, dt = self.c_run, self.state.x, self.c_run.DT
        if not self.armed:
            self.cmd = np.array([x[0], x[1], x[2], 0.0, 0.0, x[5]])
            return
        f, r = stick["forward"] * c.PILOT_SPEED, stick["right"] * c.PILOT_SPEED
        vn = f * np.cos(x[5]) - r * np.sin(x[5])
        ve = f * np.sin(x[5]) + r * np.cos(x[5])
        self.cmd[3:5] = vn, ve
        self.cmd[0:2] += np.array([vn, ve]) * dt
        self.cmd[0:2] = x[0:2] + np.clip(self.cmd[0:2] - x[0:2], -STICK_LEAD_LIMIT, STICK_LEAD_LIMIT)
        self.cmd[2] = min(0.0, self.cmd[2] - stick["up"] * self.ctrl.g["PILOT_CLIMB_SPEED"] * dt)
        self.cmd[2] = x[2] + np.clip(self.cmd[2] - x[2], -STICK_LEAD_LIMIT, STICK_LEAD_LIMIT)
        self.cmd[5] += stick["yaw"] * self.ctrl.g["YAW_RATE_MAX"] * dt
        self.cmd[5] = (self.cmd[5] + np.pi) % (2 * np.pi) - np.pi

    def tick(self, stick):
        c = self.c_run
        self._apply_live_limits()
        name = self.mode.value

        if name == "manual":
            self.manual_command(stick)
            armed = self.armed
        else:
            m = missions.MISSIONS[name]
            if m["kind"] == "rotor_outage" and self.k == m["outage_tick"]:
                c.ESC_SCALE[m["outage_rotor"]] = 0.0
            self.cmd, scheduled = missions.command(c, m, min(self.k, m["ticks"] - 1))
            armed = scheduled and self.armed

        armed = armed and not self.state.cutoff
        self.wind.steady = np.array([self.wind_n.value, self.wind_e.value, self.wind_d.value]) * KT_TO_MPS
        self.wind.intensity_pct = float(self.turb_pct.value)

        x_obs = self.state.x
        if name != "manual" and missions.MISSIONS[name]["kind"] == "noise_perturbation":
            m = missions.MISSIONS[name]
            stage = min(2, self.k // 1000)
            x_obs = missions._noisy_state(self.state.x, self.rng, m["noise_levels"][stage])

        throttle = self.ctrl.step(x_obs, self.state.v_batt, self.cmd, armed)
        hub_offsets = (plant.rotation_matrix(*self.state.x[3:6]) @ c.HUB_POS.T).T
        air = self.wind.step(-self.state.x[2], self.state.x[6:9], c.DT, hub_offsets_ned=hub_offsets)

        self.prev_x = self.state.x.copy()
        self.state, self.info = plant.step(c, self.state, throttle, armed, air)
        self.k += 1

    # ---- Rendering & telemetry -------------------------------------------
    def draw_pose(self, x, rpm, frame_dt):
        """Update aircraft pose, spinning blades, and ground grid atomically."""
        self.angle = getattr(self, "angle", np.zeros(self.c.N))
        self.angle += self.c.ROTOR_DIR * rpm * np.pi / 30 * frame_dt / 40  # Slowed 40x for visibility
        p, psi = to_view(x[:3]), x[5]
        with self.server.atomic():
            self.grid.position = (GRID_STEP * round(p[0] / GRID_STEP), GRID_STEP * round(p[1] / GRID_STEP), 0.0)
            if self.chase.value:
                cos, sin = np.cos(psi), np.sin(psi)
                self.world.wxyz = (np.cos(psi / 2), 0, 0, np.sin(psi / 2))
                self.world.position = -np.array([cos * p[0] - sin * p[1], sin * p[0] + cos * p[1], p[2]])
                self.body.position = (0.0, 0.0, 0.0)
                self.body.wxyz = quat(x[3], x[4], 0.0)
            else:
                self.world.wxyz = (1.0, 0.0, 0.0, 0.0)
                self.world.position = (0.0, 0.0, 0.0)
                self.body.position = p
                self.body.wxyz = quat(*x[3:6])
            for i, blade in enumerate(self.blades):
                blade.wxyz = (np.cos(self.angle[i] / 2), 0, 0, np.sin(self.angle[i] / 2))
        self.server.flush()

    def draw_text(self, x, info, rate, fps, rtf):
        t_now = self.k * self.c.DT
        name = self.mode.value
        state_lbl = "AUTOLAND" if self.ctrl.autoland else ("ARMED" if self.armed else "DISARMED")
        if self.state.cutoff:
            state_lbl = "BATT CUTOFF"

        if name == "manual":
            time_line = f"<b>{state_lbl}</b> &nbsp;·&nbsp; t = {t_now:.1f} s"
            progress_html = ""
        else:
            m = missions.MISSIONS[name]
            total_s = m["ticks"] * self.c.DT
            done = (self.k >= m["ticks"]) or (m["kind"] == "autoland_endurance" and self.state.cutoff)
            if m["kind"] == "autoland_endurance":
                mission_tag = "COMPLETE" if done else "RUNNING (until cutoff)"
                time_line = f"<b>{name}</b> ({state_lbl}) &nbsp;·&nbsp; {mission_tag} &nbsp;·&nbsp; t = {t_now:.1f} s"
                progress_html = ""
            else:
                pct = min(100.0, 100.0 * self.k / max(1, m["ticks"]))
                mission_tag = "<span style='color:#22a06b'>COMPLETE</span>" if done else "RUNNING"
                bar_col = "#22a06b" if done else "#2a7de1"
                time_line = f"<b>{name}</b> ({state_lbl}) &nbsp;·&nbsp; {mission_tag} &nbsp;·&nbsp; {t_now:.1f} / {total_s:.1f} s ({pct:.0f}%)"
                progress_html = (
                    f"<div style='background:#8883;height:6px;border-radius:3px;margin:4px 0 6px'>"
                    f"<div style='width:{pct:.1f}%;height:6px;border-radius:3px;background:{bar_col}'></div></div>"
                )

        self.stats.content = (
            f"<div style='font:12px/1.45 monospace'>"
            f"{time_line}{progress_html}<br>"
            f"Pos: N {x[0]:6.1f} &nbsp;E {x[1]:6.1f} &nbsp;Alt {-x[2]:5.1f} m<br>"
            f"Vel: XY {np.hypot(x[6], x[7]):5.2f} &nbsp;Up {-x[8]:+5.2f} m/s<br>"
            f"Bat: {info['v_batt']:4.1f} V &nbsp;{info['i_batt']:5.1f} A &nbsp;({100 * info['soc']:.0f}% SOC)<br>"
            f"<span style='color:#888'>Sim: {rate:.0f} Hz (x{rtf:.2f} RT) · {fps:.0f} fps</span>"
            f"</div>"
        )
        self.rpm_bars.content = bars("rpm", info["rpm"], 10000, "{:.0f}")
        self.thr_bars.content = bars("throttle", info["throttle"], 1.0, "{:.2f}")
        roll_d, pitch_d = np.degrees(x[3:5])
        yaw_d = (np.degrees(x[5]) + 180.0) % 360.0 - 180.0
        self.plot_data.append((self.k * self.c.DT, roll_d, pitch_d, yaw_d))
        if len(self.plot_data) > 1:
            self.euler_plot.data = tuple(np.array(col) for col in zip(*self.plot_data))

    def draw_extras(self):
        p = to_view(self.state.x[:3])
        self.trail.append(p)
        if len(self.trail) > 1:
            pts = np.array(self.trail)
            self.trail_handle = self.server.scene.add_line_segments(
                "/world/trail", np.stack([pts[:-1], pts[1:]], axis=1), (120, 120, 200), thickness=0.02
            )
        w = to_view(self.info["wind"])
        speed = np.linalg.norm(w)
        tail = p + np.array([0, 0, 1.0])
        if speed > 0.2:
            self.wind_arrow = self.server.scene.add_arrows(
                "/world/wind", np.array([[tail, tail + 0.3 * w]]), (0, 170, 200)
            )
        elif self.wind_arrow is not None:
            self.wind_arrow.remove()
            self.wind_arrow = None

    # ---- Real-time loop ---------------------------------------------------
    def run(self):
        c = self.c
        next_time = last_draw = stat_time = next_frame = next_panel = time.perf_counter()
        steps = frames = 0
        rate = fps = 0.0
        while True:
            now = time.perf_counter()
            stick, events = self.inputs.read()
            for e in events:
                if e == "arm":
                    self.armed = not self.armed
                elif e == "reset":
                    self.reset()

            next_time = max(next_time, now - 0.05)            # Cap catch-up lag to 50 ms
            while next_time <= now:
                if not self.paused:
                    self.tick(stick)
                    steps += 1
                next_time += c.DT

            if now >= next_frame:
                next_frame = max(next_frame + 1 / FPS, now - 1 / FPS)
                elapsed, last_draw = now - last_draw, now
                if self.info is not None:
                    part = 1.0 if self.paused else float(np.clip(1 - (next_time - now) / c.DT, 0, 1))
                    self.draw_pose(blend(self.prev_x, self.state.x, part), self.info["rpm"],
                                   0 if self.paused else elapsed)
                    frames += 1

            if self.info is not None and now >= next_panel:
                next_panel = now + 1 / PANEL_HZ
                self.target.position = to_view(self.cmd[:3])
                self.draw_text(self.state.x, self.info, rate, fps, rate * c.DT)
                self.draw_extras()

            if now - stat_time >= 1.0:
                rate, fps = steps / (now - stat_time), frames / (now - stat_time)
                steps = frames = 0
                stat_time = now

            wake = min(next_time, next_frame)
            time.sleep(max(0.0, min(0.002, wake - time.perf_counter())))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--aircraft", default=str(config.DEFAULT_AIRCRAFT))
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    c = config.load(a.aircraft)
    gains = load_gains(config.ROOT / "gains" / f"{c.NAME}.json", c)
    print(f"Open http://localhost:{a.port}   (Ctrl+C to stop)")
    try:
        App(c, gains, a.port).run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
