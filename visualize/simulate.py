"""Live simulator and replay in the browser.  Run:  python -m visualize.simulate
Then open http://localhost:8080"""
import argparse
import time
from collections import deque
from datetime import datetime
import numpy as np
import viser
import viser.uplot as uplot
from sim import config, missions, plant
from sim.controller import Controller, load_gains, gains_at
from sim.environment import Wind
from visualize.input_devices import Inputs
from visualize.viewer_keys import start_server

LEVELS = ("off", "light", "moderate", "severe")
FPS = 60                     # scene updates sent to the browser
PANEL_HZ = 5                 # text, bars, plot and trail (slow on purpose: they cause stutter)
GRID_STEP = 5.0              # m: the ground grid jumps along in whole sections
DOUBLE_CLICK_S = 0.4
YAW_STICK_LIMIT = 2.0        # m: how far the manual target may run ahead


def quat(roll, pitch, yaw):
    """Viser quaternion (z-up, body x forward y left) from NED Euler angles."""
    cr, sr, cp, sp = np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (w, x, -y, -z)


def to_view(ned):
    return np.array([ned[0], -ned[1], -ned[2]])


def blend(a, b, f):
    """State between two physics ticks, taking the short way round for angles."""
    d = b - a
    d[3:6] = (d[3:6] + np.pi) % (2 * np.pi) - np.pi
    return a + f * d


def build_drone(server, c):
    """Geometry comes from the input file."""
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
    rows = "".join(
        f"<div style='display:flex;gap:6px;align-items:center'><span style='width:26px'>M{i + 1}</span>"
        f"<div style='flex:1;background:#8883'><div style='width:{min(100, 100 * v / top):.0f}%;height:8px;"
        f"background:#2a7de1'></div></div><span style='width:44px;text-align:right'>{fmt.format(v)}</span></div>"
        for i, v in enumerate(values))
    return f"<div style='padding:0 12px;font:11px monospace'><b>{title}</b>{rows}</div>"


class App:
    def __init__(self, c, gains, port):
        self.c, self.gains = c, gains
        self.server = start_server(port)
        self.inputs = Inputs()
        self.results = config.ROOT / "results"
        self.results.mkdir(exist_ok=True)
        self.replay = None
        self.record_client = None
        self.build_scene()
        self.build_gui()
        self.reset()

    # ---- screen -----------------------------------------------------------
    def build_scene(self):
        s = self.server.scene
        s.set_up_direction("+z")
        s.configure_default_lights(cast_shadow=False)   # shadows cost frames on large windows
        self.world = s.add_frame("/world", show_axes=False)
        self.grid = s.add_grid("/world/ground", width=100, height=100, cell_size=1.0, section_size=GRID_STEP,
                               infinite_grid=True, fade_distance=80.0)
        self.body, self.blades = build_drone(self.server, self.c)
        self.target = s.add_box("/world/target", (40, 200, 90), (0.15, 0.15, 0.15), opacity=0.6)
        self.trail = deque(maxlen=150)
        self.trail_handle = None
        self.wind_arrow = None
        self.server.on_client_connect(lambda client: self.place_camera(client))
        self.last_click = {}
        s.on_click()(self.clicked)

    def clicked(self, event):
        """Double click: back to the default chase view."""
        now = time.perf_counter()
        if now - self.last_click.get(event.client_id, 0.0) < DOUBLE_CLICK_S:
            self.chase.value = True
            self.place_camera(event.client)
            now = 0.0
        self.last_click[event.client_id] = now

    def place_camera(self, client):
        """In chase mode the camera stays put and the world moves under the aircraft."""
        client.camera.position = (-4.5, 0.0, 2.0)
        client.camera.look_at = (0.0, 0.0, 0.0)

    def build_gui(self):
        g = self.server.gui
        left = g.add_panel()
        with left.add_tab("Flight"):
            self.stats = g.add_markdown("")
            self.rpm_bars = g.add_html("")
            self.thr_bars = g.add_html("")
            self.plot_data = deque(maxlen=100)           # 20 s at 5 Hz
            empty = tuple(np.zeros(2) for _ in range(4))
            self.euler_plot = g.add_uplot(
                empty, (uplot.Series(label="t"), uplot.Series(label="roll", stroke="red", width=1.5),
                        uplot.Series(label="pitch", stroke="green", width=1.5),
                        uplot.Series(label="yaw", stroke="blue", width=1.5)),
                title="Euler angles [deg]", scales={"x": uplot.Scale(time=False)}, aspect=1.6)
        left.float(x=10, y=10, width=320)
        g.add_markdown("**Keys** W/S forward/back, A/D left/right, up/down climb, left/right yaw, "
                       "space arm, R reset\n\n**Pad** right stick move, left stick climb/yaw, A arm, B reset\n\n"
                       + "; ".join(self.inputs.status))
        with g.add_folder("Flight computer"):
            self.arm_button = g.add_button("Arm / disarm (space)")
            self.reset_button = g.add_button("Reset (R)")
            self.pause = g.add_checkbox("Pause", False)
            self.mode = g.add_dropdown("Mode", ("manual",) + tuple(missions.MISSIONS))
            self.alpha = g.add_slider("Alpha", 0.0, 1.0, 0.05, self.c.ALPHA)
            self.chase = g.add_checkbox("Chase camera", True)
        with g.add_folder("Environment"):
            self.wind_n = g.add_slider("Wind north m/s", -10, 10, 0.5, self.c.WIND_STEADY_NED[0])
            self.wind_e = g.add_slider("Wind east m/s", -10, 10, 0.5, self.c.WIND_STEADY_NED[1])
            level = self.c.TURBULENCE if self.c.TURBULENCE in LEVELS else "off"
            self.turb = g.add_dropdown("Turbulence", LEVELS, initial_value=level)
        with g.add_folder("Save and replay"):
            save = g.add_button("Save run and plots")
            self.files = g.add_dropdown("Saved run", self.saved_runs())
            load = g.add_button("Load / play")
            live = g.add_button("Back to live")
            self.scrub = g.add_slider("Replay position", 0.0, 1.0, 0.001, 0.0)
            record = g.add_button("Record loaded run to MP4")
        self.server.gui.main_panel.dock_right()
        self.chase.on_update(lambda _: [self.place_camera(cl) for cl in self.server.get_clients().values()])
        self.arm_button.on_click(lambda _: self.inputs.events.append("arm"))
        self.reset_button.on_click(lambda _: self.inputs.events.append("reset"))
        self.mode.on_update(lambda _: self.inputs.events.append("reset"))
        save.on_click(lambda _: self.inputs.events.append("save"))
        load.on_click(lambda _: self.load_replay())
        live.on_click(lambda _: setattr(self, "replay", None))
        record.on_click(lambda e: setattr(self, "record_client", e.client))

    def saved_runs(self):
        runs = sorted(str(p.relative_to(self.results)) for p in self.results.glob("*/*.npz"))
        return tuple(runs[::-1]) or ("none",)

    # ---- simulation -------------------------------------------------------
    def reset(self):
        c, name = self.c, self.mode.value
        ground = name == "manual" or missions.MISSIONS[name].get("ground_start")
        x = np.zeros(12)
        if not ground:
            x[2] = -10.0
        dod = c.DOD_FULL if name == "manual" else missions.MISSIONS[name].get("dod", c.DOD_FULL)
        self.state = plant.initial_state(c, x=x, omega=None if ground else missions.hover_omega(c), dod=dod)
        self.ctrl = Controller(c, gains_at(self.gains, self.alpha.value))
        self.wind = Wind([0, 0, 0], self.turb.value, c.WIND_SEED)
        self.armed = name != "manual"
        self.cmd = np.array([0, 0, x[2], 0, 0, 0.0])
        self.k, self.info, self.log = 0, None, missions.Log()
        self.prev_x = self.state.x.copy()
        self.trail.clear()
        self.plot_data.clear()

    def manual_command(self, stick):
        c, x, dt = self.c, self.state.x, self.c.DT
        if not self.armed:
            self.cmd = np.array([x[0], x[1], x[2], 0, 0, x[5]])
            return
        f, r = stick["forward"] * c.PILOT_SPEED, stick["right"] * c.PILOT_SPEED
        vn = f * np.cos(x[5]) - r * np.sin(x[5])
        ve = f * np.sin(x[5]) + r * np.cos(x[5])
        self.cmd[3:5] = vn, ve
        self.cmd[0:2] += np.array([vn, ve]) * dt
        self.cmd[0:2] = x[0:2] + np.clip(self.cmd[0:2] - x[0:2], -YAW_STICK_LIMIT, YAW_STICK_LIMIT)
        self.cmd[2] = min(0.0, self.cmd[2] - stick["up"] * self.ctrl.g["PILOT_CLIMB_SPEED"] * dt)
        self.cmd[2] = x[2] + np.clip(self.cmd[2] - x[2], -YAW_STICK_LIMIT, YAW_STICK_LIMIT)
        self.cmd[5] += stick["yaw"] * self.ctrl.g["YAW_RATE_MAX"] * dt
        self.cmd[5] = (self.cmd[5] + np.pi) % (2 * np.pi) - np.pi

    def tick(self, stick):
        c = self.c
        name = self.mode.value
        if name == "manual":
            self.manual_command(stick)
            armed = self.armed
        else:
            m = missions.MISSIONS[name]
            self.cmd, scheduled = missions.command(c, m, min(self.k, m["ticks"] - 1))
            armed = scheduled and self.armed
        armed = armed and not self.state.cutoff
        self.wind.steady = np.array([self.wind_n.value, self.wind_e.value, c.WIND_STEADY_NED[2]])
        self.wind.level = self.turb.value
        throttle = self.ctrl.step(self.state.x, self.state.v_batt, self.cmd, armed)
        air = self.wind.step(-self.state.x[2], self.state.x[6:9], c.DT)
        self.prev_x = self.state.x.copy()
        self.state, self.info = plant.step(c, self.state, throttle, armed, air)
        self.k += 1
        i = self.info
        self.log.add(t=self.k * c.DT, x=self.state.x, cmd=self.cmd, throttle=i["throttle"], rpm=i["rpm"],
                     v_batt=i["v_batt"], i_batt=i["i_batt"], p_elec=i["p_elec"], p_shaft=i["p_shaft"],
                     soc=i["soc"], wind=i["wind"])

    def save_run(self):
        if not self.log:
            return
        from visualize.make_plots import history_figure
        folder = self.results / datetime.now().strftime("%Y%m%d_%H%M%S")
        folder.mkdir(parents=True, exist_ok=True)
        log = self.log.finish()
        np.savez_compressed(folder / "run.npz", **log)
        history_figure(log, folder / "run.png", f"run, mode {self.mode.value}")
        self.files.options = self.saved_runs()
        self.files.value = str((folder / "run.npz").relative_to(self.results))
        print("saved", folder)

    def load_replay(self):
        path = self.results / self.files.value
        if path.exists():
            self.replay = dict(np.load(path))
            self.scrub.value = 0.0
            self.replay_time = 0.0

    # ---- drawing ----------------------------------------------------------
    def draw_pose(self, x, rpm, frame_dt):
        """Send aircraft, blades and world as one message so they never disagree on screen."""
        self.angle = getattr(self, "angle", np.zeros(self.c.N))
        # slowed 40x so that rotation is visible
        self.angle += self.c.ROTOR_DIR * rpm * np.pi / 30 * frame_dt / 40
        p, psi = to_view(x[:3]), x[5]
        with self.server.atomic():
            # keep a grid patch under the aircraft; snapping to the grid spacing hides the jump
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
        self.stats.content = (
            f"**{'ARMED' if self.armed else 'DISARMED'}** t = {self.k * self.c.DT:.1f} s\n\n"
            f"pos N {x[0]:.1f}  E {x[1]:.1f}  height {-x[2]:.1f} m\n\n"
            f"V in-plane {np.hypot(x[6], x[7]):.2f} m/s, Vz up {-x[8]:.2f} m/s\n\n"
            f"physics {rate:.0f} Hz (x{rtf:.2f} real time), sending {fps:.0f} fps\n\n"
            f"battery {info['v_batt']:.1f} V, {info['i_batt']:.1f} A, SOC {100 * info['soc']:.0f}%")
        self.rpm_bars.content = bars("rpm", info["rpm"], 10000, "{:.0f}")
        self.thr_bars.content = bars("throttle", info["throttle"], 1.0, "{:.2f}")
        self.plot_data.append((self.k * self.c.DT, *np.degrees(x[3:6])))
        if len(self.plot_data) > 1:
            self.euler_plot.data = tuple(np.array(col) for col in zip(*self.plot_data))

    def record(self, client):
        import imageio.v2 as imageio
        data, c = self.replay, self.c
        if data is None:
            print("load a saved run first")
            return
        path = (self.results / self.files.value).with_suffix(".mp4")
        path = path.with_name(f"{path.stem}_{datetime.now():%H%M%S}.mp4")
        step = max(1, int(round(1 / (30 * c.DT))))
        frames = range(0, len(data["t"]), step)
        print(f"recording {len(frames)} frames; keep the browser tab visible")
        try:
            with imageio.get_writer(path, fps=1 / (step * c.DT), macro_block_size=16) as video:
                for k in frames:
                    self.draw_pose(data["x"][k], data["rpm"][k], step * c.DT)
                    client.flush()
                    video.append_data(client.get_render(height=720, width=1280))
            print("video saved", path)
        except RuntimeError as error:                    # browser tab closed or timed out
            print("recording stopped:", error)

    # ---- main loop ----------------------------------------------------------
    def run(self):
        c = self.c
        next_time = last_draw = stat_time = next_frame = next_panel = time.perf_counter()
        steps = frames = 0
        rate = fps = 0.0
        alpha = self.alpha.value
        stick = {"forward": 0, "right": 0, "up": 0, "yaw": 0}
        while True:
            now = time.perf_counter()
            stick, events = self.inputs.read()
            for e in events:
                if e == "arm":
                    self.armed = not self.armed
                elif e == "reset":
                    self.replay = None
                    self.reset()
                elif e == "save":
                    self.save_run()
            if self.record_client is not None:
                self.record(self.record_client)
                self.record_client = None
                next_time = next_frame = time.perf_counter()
                continue
            if self.alpha.value != alpha:
                alpha = self.alpha.value
                self.ctrl.g = gains_at(self.gains, alpha)

            if self.replay is None:                          # physics on its own 100 Hz clock
                next_time = max(next_time, now - 0.05)       # never catch up more than 50 ms
                while next_time <= now:
                    if not self.pause.value:
                        self.tick(stick)
                        steps += 1
                    next_time += c.DT
            else:
                next_time = now

            if now >= next_frame:                            # drawing on a 60 Hz clock
                next_frame = max(next_frame + 1 / FPS, now - 1 / FPS)
                elapsed, last_draw = now - last_draw, now
                if self.replay is not None:
                    self.replay_step(elapsed)
                    frames += 1
                elif self.info is not None:
                    part = 1.0 if self.pause.value else float(np.clip(1 - (next_time - now) / c.DT, 0, 1))
                    self.draw_pose(blend(self.prev_x, self.state.x, part), self.info["rpm"],
                                   0 if self.pause.value else elapsed)
                    frames += 1

            if self.replay is None and self.info is not None and now >= next_panel:
                next_panel = now + 1 / PANEL_HZ
                self.target.position = to_view(self.cmd[:3])
                self.draw_text(self.state.x, self.info, rate, fps, rate * c.DT)
                self.draw_extras()
            if now - stat_time >= 1.0:
                rate, fps = steps / (now - stat_time), frames / (now - stat_time)
                steps = frames = 0
                stat_time = now
                self.sent_fps = fps
            wake = next_frame if self.replay is not None else min(next_time, next_frame)
            time.sleep(max(0.0, min(0.002, wake - time.perf_counter())))

    def draw_extras(self):
        p = to_view(self.state.x[:3])
        self.trail.append(p)
        if len(self.trail) > 1:
            pts = np.array(self.trail)
            self.trail_handle = self.server.scene.add_line_segments(
                "/world/trail", np.stack([pts[:-1], pts[1:]], axis=1), (120, 120, 200), thickness=0.02)
        w = to_view(self.info["wind"])
        speed = np.linalg.norm(w)
        tail = p + np.array([0, 0, 1.0])
        if speed > 0.2:
            self.wind_arrow = self.server.scene.add_arrows("/world/wind", np.array([[tail, tail + 0.3 * w]]), (0, 170, 200))
        elif self.wind_arrow is not None:
            self.wind_arrow.remove()
            self.wind_arrow = None

    def replay_step(self, elapsed):
        data = self.replay
        if data is None:
            return
        duration = float(data["t"][-1])
        if abs(self.scrub.value - getattr(self, "shown", 0.0)) > 0.002:      # user moved the slider
            self.replay_time = self.scrub.value * duration
        elif not self.pause.value:
            self.replay_time = min(duration, self.replay_time + min(elapsed, 0.1))
        self.shown = self.scrub.value = round(self.replay_time / duration, 3)
        pos = np.clip(self.replay_time / self.c.DT - 1, 0, len(data["t"]) - 1)
        k = int(pos)
        x = blend(data["x"][k], data["x"][min(k + 1, len(data["t"]) - 1)], pos - k)
        self.draw_pose(x, data["rpm"][k], 0 if self.pause.value else min(elapsed, 0.1))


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