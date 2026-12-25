"""Live 3D browser simulator and flight telemetry dashboard.

Run:  python -m visualize.simulate
Then open http://localhost:8080
"""
import argparse
import copy
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from collections import deque
import numpy as np
import viser.uplot as uplot
from sim import config, inflow, missions, plant
from sim.controller import Controller, gains_at, load_gains
from sim.environment import Wind
from solver import controller_optimize
from visualize.input_devices import Inputs
from visualize.viewer_keys import start_server

FPS = 60                     # 3D scene, bars, target, wind arrow, and timer update rate [Hz]
PLOT_HZ = 10                 # Euler uplot & flight trail rate [Hz] (heavier browser redraws)
GRID_STEP = 5.0              # Ground grid snaps in whole sections [m]
DOUBLE_CLICK_S = 0.4
STICK_LEAD_LIMIT = 2.0       # Max distance manual setpoint leads aircraft [m]
WAKE_NR, WAKE_NA = 5, 24     # On-disk inflow heatmap resolution (radial x azimuth)
WAKE_RINGS, WAKE_CIRC = 6, 16  # Skewed wake funnel resolution (axial bands x circumferential)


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
    """Interpolate vectors between physics ticks with shortest-way angle wrapping on [3:6]."""
    d = b - a
    if len(d) >= 6:
        d[3:6] = (d[3:6] + np.pi) % (2 * np.pi) - np.pi
    return a + f * d


def _load_mission_csv_results():
    """Read pass/fail results from the newest results/*/missions_summary.csv, if present."""
    results_dir = config.ROOT / "results"
    if not results_dir.exists():
        return {}
    csvs = sorted(results_dir.glob("*/missions_summary.csv"))
    if not csvs:
        return {}
    out = {}
    with open(csvs[-1], newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mid = row.get("mission", "").strip()
            res = row.get("result", "").strip().upper()
            if mid and res in ("PASS", "FAIL"):
                out[mid] = res.lower()
    return out


def _wake_colormap(vals, vmax):
    """Map velocity magnitudes [0, vmax] to RGB uint8 (blue -> cyan -> green -> yellow -> red)."""
    t = np.clip(np.asarray(vals, dtype=float) / max(vmax, 1e-6), 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    rgb_stops = np.array([
        [30, 70, 210],
        [0, 190, 230],
        [50, 210, 90],
        [245, 210, 40],
        [235, 55, 45],
    ], dtype=float)
    r = np.interp(t, stops, rgb_stops[:, 0])
    g = np.interp(t, stops, rgb_stops[:, 1])
    b = np.interp(t, stops, rgb_stops[:, 2])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def build_drone(server, c):
    """Build 3D fuselage, arms, rotor disks, and spinning blades from aircraft config."""
    scene = server.scene
    body = scene.add_frame("/drone", show_axes=False)
    scene.add_box("/drone/fuselage", (60, 60, 70), (c.FUSELAGE_LENGTH, c.FUSELAGE_WIDTH, c.FUSELAGE_HEIGHT))
    scene.add_box("/drone/nose", (240, 200, 0), (0.08, 0.08, 0.04), position=(c.FUSELAGE_LENGTH / 2, 0, 0.1))
    blades, disks = [], []
    for i in range(c.N):
        hub = np.array([c.HUB_X[i], -c.HUB_Y[i], -c.HUB_POS[i, 2]])
        color = (40, 120, 220) if c.ROTOR_DIR[i] > 0 else (220, 80, 60)
        root = np.array([np.clip(hub[0], -c.FUSELAGE_LENGTH / 2, c.FUSELAGE_LENGTH / 2), 0, hub[2]])
        scene.add_line_segments(f"/drone/arm{i}", np.array([[root, hub]]), (30, 30, 30), thickness=0.025)
        disks.append(scene.add_cylinder(f"/drone/disk{i}", c.R, 0.004, color, opacity=0.18, position=tuple(hub)))
        blade = scene.add_frame(f"/drone/rotor{i}", show_axes=False, position=(hub[0], hub[1], hub[2] + 0.006))
        scene.add_box(f"/drone/rotor{i}/blade", color, (2 * c.R, c.CHORD, 0.008))
        blades.append(blade)
    return body, blades, disks


def _colorbar_html(vmax, v_thresh):
    """Build compact HTML colorbar matching _wake_colormap over [0, vmax] with v_thresh tick."""
    pct = float(np.clip(100.0 * v_thresh / max(vmax, 1e-6), 0.0, 100.0))
    grad = "linear-gradient(90deg, rgb(30,70,210) 0%, rgb(0,190,230) 25%, rgb(50,210,90) 50%, rgb(245,210,40) 75%, rgb(235,55,45) 100%)"
    ticks = "".join(f"<span>{0.25 * k * vmax:.1f}</span>" for k in range(5))
    return (
        f"<div style='font:11px/1.3 monospace;padding:2px 4px'>"
        f"<div style='display:flex;justify-content:space-between;margin-bottom:3px'>"
        f"<b>Inflow / wake |v| [m/s]</b><span>cutoff: {v_thresh:.2f}</span></div>"
        f"<div style='position:relative;height:12px;border-radius:3px;background:{grad};border:1px solid #4446'>"
        f"<div style='position:absolute;left:{pct:.1f}%;top:-2px;bottom:-2px;width:2px;background:#fff;"
        f"box-shadow:0 0 2px #000'></div></div>"
        f"<div style='display:flex;justify-content:space-between;margin-top:2px;color:#aaa'>{ticks}</div>"
        f"</div>"
    )


def _build_wake_meshes(server, c):
    """Prebuild 5 batched disk-heatmap rings + 6*N skewed funnel bands (initially hidden)."""
    scene = server.scene
    dpsi = 2.0 * np.pi / WAKE_NA
    psi_a = np.arange(WAKE_NA) * dpsi
    disk_handles = []

    # Unit quad template per radial ring, instanced across (N rotors x WAKE_NA azimuths)
    faces_q = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    pos_disk = np.repeat(
        np.column_stack([c.HUB_X, -c.HUB_Y, -c.HUB_POS[:, 2] + 0.001]),
        WAKE_NA, axis=0,
    ).astype(np.float32)
    wxyz_ring = np.column_stack([
        np.cos(0.5 * psi_a), np.zeros(WAKE_NA), np.zeros(WAKE_NA), np.sin(0.5 * psi_a)
    ])
    wxyz_disk = np.tile(wxyz_ring, (c.N, 1)).astype(np.float32)
    colors_init = np.full((c.N * WAKE_NA, 3), 80, dtype=np.uint8)

    for ir in range(WAKE_NR):
        r0 = ir / WAKE_NR * c.R
        r1 = (ir + 1) / WAKE_NR * c.R
        c0, s0 = np.cos(-0.5 * dpsi), np.sin(-0.5 * dpsi)
        c1, s1 = np.cos(0.5 * dpsi), np.sin(0.5 * dpsi)
        verts = np.array([
            [r0 * c0, r0 * s0, 0.0],
            [r1 * c0, r1 * s0, 0.0],
            [r1 * c1, r1 * s1, 0.0],
            [r0 * c1, r0 * s1, 0.0],
        ], dtype=np.float32)
        h = scene.add_batched_meshes_simple(
            f"/drone/wake_disk_{ir}", verts, faces_q, wxyz_disk, pos_disk,
            batched_colors=colors_init, opacity=None, side="double",
            cast_shadow=False, receive_shadow=False, visible=False,
        )
        disk_handles.append(h)

    # Fixed topology for each axial ring band of the skewed wake funnel
    idx = np.arange(WAKE_CIRC, dtype=np.uint32)
    nxt = (idx + 1) % WAKE_CIRC
    f1 = np.column_stack([idx, idx + WAKE_CIRC, nxt + WAKE_CIRC])
    f2 = np.column_stack([idx, nxt + WAKE_CIRC, nxt])
    funnel_faces = np.vstack([f1, f2]).astype(np.uint32)
    verts_init = np.zeros((2 * WAKE_CIRC, 3), dtype=np.float32)
    funnel_handles = []
    for i in range(c.N):
        rings = [
            scene.add_mesh_simple(
                f"/drone/wake_funnel_{i}_{k}", verts_init, funnel_faces,
                color=(40, 180, 230), opacity=0.22, side="double",
                cast_shadow=False, receive_shadow=False, visible=False,
            )
            for k in range(WAKE_RINGS)
        ]
        funnel_handles.append(rings)

    return disk_handles, funnel_handles, psi_a


def bars(title, values, top, fmt):
    """Render compact HTML bar gauges for per-motor RPM and throttle."""
    rows = "".join(
        f"<div style='display:flex;gap:6px;align-items:center'><span style='width:26px'>M{i + 1}</span>"
        f"<div style='flex:1;background:#8883'><div style='width:{min(100, 100 * v / top):.0f}%;height:8px;"
        f"background:#2a7de1'></div></div><span style='width:44px;text-align:right'>{fmt.format(v)}</span></div>"
        for i, v in enumerate(values)
    )
    return f"<div style='padding:0 10px;font:11px monospace'><b>{title}</b>{rows}</div>"


def _ask_gains_path(mode, initial_dir, default_name):
    """Open a native file dialog in `initial_dir` in an isolated Tk process."""
    code = (
        "import tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "root.attributes('-topmost', True)\n"
        f"d, f = {repr(str(initial_dir))}, {repr(str(default_name))}\n"
        "ft = [('JSON files', '*.json')]\n"
        + (
            "p = filedialog.asksaveasfilename(parent=root, initialdir=d, initialfile=f, "
            "defaultextension='.json', filetypes=ft, title='Save controller gains JSON')\n"
            if mode == "save" else
            "p = filedialog.askopenfilename(parent=root, initialdir=d, filetypes=ft, "
            "title='Load controller gains JSON')\n"
        )
        + "root.destroy()\n"
        "print(p or '')\n"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    chosen = out.strip()
    return Path(chosen).resolve() if chosen else None


def _sha_status_html(c, gains, gains_path):
    """Render SHA match/mismatch status card for the Viser right panel."""
    cfg_sha = c.HASH
    ctrl_sha = str(gains.get("hash", "missing"))
    fname = gains_path.name if gains_path is not None else "unknown"
    matched = cfg_sha == ctrl_sha
    if matched:
        return (
            "<div style='font:11.5px/1.4 monospace;padding:6px 8px;border-radius:4px;"
            "background:#1a7f3722;border:1px solid #22a06b'>"
            f"<b style='color:#22a06b'>SHA MATCHED</b><br>"
            f"Config: <code>{cfg_sha}</code><br>"
            f"Gains ({fname}): <code>{ctrl_sha}</code>"
            "</div>"
        )
    return (
        "<div style='font:11.5px/1.4 monospace;padding:6px 8px;border-radius:4px;"
        "background:#d9770626;border:1px solid #f59e0b'>"
        "<b style='color:#f59e0b'>WARNING: SHA MISMATCH</b><br>"
        f"Config: <code>{cfg_sha}</code> &ne; Gains ({fname}): <code>{ctrl_sha}</code><br>"
        "Simulation still runs; re-optimize (Make) or Load matching gains."
        "</div>"
    )


def _opt_progress_html(stage, frac, note=""):
    """Render optimizer progress bar across hard, soft, objective, and plot making."""
    stages = ("hard", "soft", "objective", "plot making")
    pct = float(np.clip(100.0 * frac, 0.0, 100.0))
    pills = "".join(
        f"<span style='flex:1;text-align:center;padding:2px 2px;border-radius:3px;"
        f"background:{'#2a7de1' if s == stage else ('#22a06b' if stage == 'done' else '#8883')};"
        f"color:{'#fff' if (s == stage or stage == 'done') else '#aaa'};font-size:10px'>{s}</span>"
        for s in stages
    )
    bar_col = "#22a06b" if stage == "done" else ("#ef4444" if stage == "error" else "#2a7de1")
    status_txt = note or ("Idle" if stage == "idle" else f"{stage} ({pct:.0f}%)")
    return (
        "<div style='font:11px/1.35 monospace;padding:4px 2px'>"
        f"<div style='display:flex;gap:3px;margin-bottom:4px'>{pills}</div>"
        f"<div style='background:#8883;height:8px;border-radius:4px;overflow:hidden'>"
        f"<div style='width:{pct:.1f}%;height:8px;background:{bar_col};transition:width 0.15s'></div></div>"
        f"<div style='margin-top:3px;color:#ccc;word-break:break-word'>{status_txt}</div>"
        "</div>"
    )


# ---------------------------------------------------------------------------
# Task 2: Live Simulator App (Scene, GUI Sliders, 100 Hz Loop, 60 Hz Render)
# ---------------------------------------------------------------------------
class App:
    def __init__(self, c, gains, port, aircraft_path=config.DEFAULT_AIRCRAFT, gains_path=None):
        self.c, self.gains = c, gains
        self.aircraft_path = Path(aircraft_path).resolve()
        self.gains_path = Path(gains_path).resolve() if gains_path else (config.ROOT / "gains" / f"{c.NAME}.json").resolve()
        self._config_mtimes = self._read_config_mtimes()
        self._optimizing = False
        self._dialog_open = False
        self._pending_apply = None
        self._opt_progress = ("idle", 0.0, "Idle")
        self._opt_dirty = False
        self.server = start_server(port)
        self.inputs = Inputs(has_client=lambda: len(self.server.get_clients()) > 0)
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
        self.body, self.blades, self.disks = build_drone(self.server, self.c)
        self.wake_disks, self.wake_funnels, self._wake_psi = _build_wake_meshes(self.server, self.c)
        self._wake_was_on = False
        self.target = s.add_box("/world/target", (40, 200, 90), (0.15, 0.15, 0.15), opacity=0.6)
        self.trail = deque(maxlen=150)
        self.trail_handle = None
        self.wind_arrows = None
        self.server.on_client_connect(lambda client: self.place_camera(client))
        self.last_click = {}
        s.on_click()(self.clicked)

    def clicked(self, event):
        """Double-click viewport to snap back to centered chase view."""
        now = time.perf_counter()
        if now - self.last_click.get(event.client_id, 0.0) < DOUBLE_CLICK_S:
            self.place_camera(event.client)
            now = 0.0
        self.last_click[event.client_id] = now

    def place_camera(self, client):
        """Default symmetric chase view behind the aircraft."""
        client.camera.position = (-4.5, 0.0, 2.0)
        client.camera.look_at = (0.0, 0.0, 0.0)

    # ---- Dashboard GUI controls ------------------------------------------
    def _bounds_for_alpha(self, alpha):
        """Return (xy_max, z_max, yaw_max_deg) slider upper bounds for alpha in [0, 1]."""
        g_a = gains_at(self.gains, alpha)
        xy_max = round(5.0 + 15.0 * alpha, 1)
        z_max = round(float(g_a["PILOT_CLIMB_SPEED"]), 2)
        yaw_max = round(20.0 + 40.0 * alpha, 1)
        return xy_max, z_max, yaw_max

    def build_gui(self):
        g = self.server.gui
        xy_max, z_max, yaw_max = self._bounds_for_alpha(self.c.ALPHA)

        left = g.add_panel()
        with left.add_tab("Flight"):
            self.stats = g.add_html("")
            self.rpm_bars = g.add_html("")
            self.thr_bars = g.add_html("")
            self.plot_data = deque(maxlen=100)           # 10 s window at 10 Hz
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
        left.dock_left()
        left.set_width(300)

        self.right_timer = g.add_html("")
        g.add_markdown(
            "**Keys** W/S forward/back, A/D left/right, up/down climb, left/right yaw, "
            "space arm, R reset\n\n**Pad** right stick move, left stick climb/yaw, A arm, B reset\n\n"
            + "; ".join(self.inputs.status)
        )
        with g.add_folder("Flight computer"):
            self._mission_status = _load_mission_csv_results()
            self._mode_keys = {}
            self._updating_mode = False
            self._rebuild_mode_options()
            self.mode = g.add_dropdown("Mode", tuple(self._mode_keys))
            self.arm_button = g.add_button("Arm / disarm (space)")
            self.pause_button = g.add_button("Pause", color="blue")
            self.reset_button = g.add_button("Reset vehicle (R)")
            self.reset_tuning_button = g.add_button("Reset tuning defaults")
            self.alpha = g.add_slider("Alpha", 0.0, 1.0, 0.05, float(self.c.ALPHA))
            self.autoland_v = g.add_slider("Autoland pack V", round(float(self.c.V_MIN), 1),
                                           round(float(self.c.V_NOM), 1), 0.2, float(self.c.V_AUTOLAND))
            self.xy_speed = g.add_slider("XY max speed m/s", 0.5, xy_max, 0.5,
                                         min(xy_max, float(self.c.PILOT_SPEED)))
            self.z_speed = g.add_slider("Z max speed m/s", 0.5, z_max, 0.1, z_max)
            self.yaw_rate = g.add_slider("Yaw rate max deg/s", 5.0, yaw_max, 5.0, min(yaw_max, 30.0))

        with g.add_folder("Environment"):
            self.wind_n = g.add_slider("Wind north m/s", -15.0, 15.0, 0.5, float(self.c.WIND_STEADY_NED[0]))
            self.wind_e = g.add_slider("Wind east m/s", -15.0, 15.0, 0.5, float(self.c.WIND_STEADY_NED[1]))
            self.wind_d = g.add_slider("Wind down m/s", -5.0, 5.0, 0.5, float(self.c.WIND_STEADY_NED[2]))
            self.turb_pct = g.add_slider("Turbulence %", 0.0, 30.0, 1.0, float(self.c.TURBULENCE_PCT))

        with g.add_folder("Aerodynamics / Wake"):
            self.show_wake = g.add_checkbox("Show rotor wakes", initial_value=False)
            self.wake_thresh = g.add_slider(
                "Wake cutoff v_thresh [m/s]", 0.2, round(float(self.c.V_HOVER_IND), 1),
                0.1, round(float(self.c.WAKE_V_THRESH), 2),
            )

        with g.add_folder("Controller SHA"):
            self.sha_html = g.add_html(_sha_status_html(self.c, self.gains, self.gains_path))

        with g.add_folder("Controller Gains"):
            self.controller_buttons = g.add_button_group("Controller", ("Make", "Load"))
            self.opt_progress_html = g.add_html(_opt_progress_html("idle", 0.0, "Idle"))

        self.paused = False
        self.colorbar_panel = g.add_panel(visible=False)
        with self.colorbar_panel.add_tab("Wake scale"):
            self.colorbar_html = g.add_html(_colorbar_html(1.8 * self.c.V_HOVER_IND, float(self.wake_thresh.value)))
        self.colorbar_panel.float(x=16, y=-16, width=320)
        self.wake_thresh.on_update(
            lambda _: setattr(self.colorbar_html, "content", _colorbar_html(1.8 * self.c.V_HOVER_IND, float(self.wake_thresh.value)))
        )

        self.server.gui.main_panel.dock_right()
        self.arm_button.on_click(lambda _: self.inputs.events.append("arm"))
        self.pause_button.on_click(lambda _: self._toggle_pause())
        self.reset_button.on_click(lambda _: self.inputs.events.append("reset"))
        self.reset_tuning_button.on_click(lambda _: self.reset_tuning())
        self.mode.on_update(lambda _: None if self._updating_mode else self.inputs.events.append("reset"))
        self.alpha.on_update(lambda _: self._on_alpha_change())
        self.controller_buttons.on_click(self._on_controller_button)

    def _rebuild_mode_options(self):
        """Build ordered Mode dropdown labels from current per-mission status ('pass'/'fail'/'--')."""
        self._mode_keys = {"manual": "manual"}
        self._key_to_label = {"manual": "manual"}
        for key, m in missions.MISSIONS.items():
            tag = self._mission_status.get(key, "--")
            label = f"{key} ({tag}): {m['name']}"
            self._mode_keys[label] = key
            self._key_to_label[key] = label

    def _set_mission_status(self, key, status):
        """Update one mission's dropdown label to (pass)/(fail) without resetting the live view."""
        self._mission_status[key] = status
        cur_key = self._mode_key()
        self._rebuild_mode_options()
        self._updating_mode = True
        try:
            self.mode.options = tuple(self._mode_keys)
            self.mode.value = self._key_to_label[cur_key]
        finally:
            self._updating_mode = False

    def _toggle_pause(self):
        self.paused = not self.paused
        self.pause_button.label = "Paused" if self.paused else "Pause"
        self.pause_button.color = "gray" if self.paused else "blue"

    def _on_alpha_change(self):
        """Update gains and speed/yaw upper bounds from Alpha without overwriting current values."""
        self.ctrl.g = gains_at(self.gains, self.alpha.value)
        xy_max, z_max, yaw_max = self._bounds_for_alpha(self.alpha.value)
        for slider, bound in ((self.xy_speed, xy_max), (self.z_speed, z_max), (self.yaw_rate, yaw_max)):
            slider.max = bound
            if slider.value > bound:
                slider.value = bound

    def _read_config_mtimes(self):
        """Return mtimes of active aircraft config and its stand CSV."""
        csv_path = self.aircraft_path.parent / self.c.STAND_CSV
        return (
            self.aircraft_path.stat().st_mtime if self.aircraft_path.exists() else 0.0,
            csv_path.stat().st_mtime if csv_path.exists() else 0.0,
        )

    def _refresh_sha_banner(self):
        """Refresh SHA match/mismatch HTML indicator in the right panel."""
        self.sha_html.content = _sha_status_html(self.c, self.gains, self.gains_path)

    def _check_config_reload(self):
        """Reload aircraft config if edited on disk and update SHA warning live."""
        try:
            mtimes = self._read_config_mtimes()
            if mtimes != self._config_mtimes:
                self._config_mtimes = mtimes
                self.c = config.load(self.aircraft_path)
                self._refresh_sha_banner()
        except Exception:
            pass

    def _on_controller_button(self, event):
        """Handle Make / Load controller button clicks in the right panel."""
        if self._optimizing or self._dialog_open:
            return
        action = event.target.value
        gains_dir = config.ROOT / "gains"
        gains_dir.mkdir(parents=True, exist_ok=True)
        self._dialog_open = True
        try:
            mode = "save" if action == "Make" else "open"
            chosen = _ask_gains_path(mode, gains_dir, self.gains_path.name)
        finally:
            self._dialog_open = False

        if chosen is None:
            return

        if action == "Load":
            try:
                loaded = load_gains(chosen, self.c)
                if "anchors" not in loaded:
                    raise ValueError("Selected JSON has no 'anchors' key")
            except Exception as exc:
                self._opt_progress = ("error", 0.0, f"Load failed: {exc}")
                self._opt_dirty = True
                return
            self._pending_apply = (None, chosen, loaded, f"Loaded {chosen.name}")
            return

        # Make controller: optimize gains in background and generate optimizer plots
        self._optimizing = True
        self._opt_progress = ("hard", 0.0, f"Starting optimization -> {chosen.name}")
        self._opt_dirty = True
        threading.Thread(target=self._run_make_controller, args=(chosen,), daemon=True).start()

    def _run_make_controller(self, chosen_path):
        """Background worker for Make controller: optimize, save JSON, generate plots."""
        def on_prog(stage, frac):
            self._opt_progress = (stage, frac, f"{stage} ({100.0 * frac:.0f}%)")
            self._opt_dirty = True

        try:
            c_opt = config.load(self.aircraft_path)
            gains, results, outer_res, yaw_reports, lin = controller_optimize.optimize(
                c_opt, verbose=True, progress=on_prog,
            )
            chosen_path.write_text(json.dumps(gains, indent=2), encoding="utf-8")
            folder = config.ROOT / "results" / datetime.now().strftime("%Y%m%d_%H%M%S") / "optimizer"
            controller_optimize.write_report(
                c_opt, folder, results, outer_res, yaw_reports, gains, lin, progress=on_prog,
            )
            rel_folder = folder.relative_to(config.ROOT)
            self._pending_apply = (c_opt, chosen_path, gains, f"Saved {chosen_path.name} & plots -> {rel_folder}")
        except Exception as exc:
            self._opt_progress = ("error", 0.0, f"Optimize failed: {exc}")
            self._opt_dirty = True
        finally:
            self._optimizing = False

    def reset_tuning(self):
        """Reset all tuning/limit parameters to default aircraft values (without resetting vehicle)."""
        self.alpha.value = float(self.c.ALPHA)
        self._on_alpha_change()
        self.autoland_v.value = float(self.c.V_AUTOLAND)
        self.xy_speed.value = min(self.xy_speed.max, float(self.c.PILOT_SPEED))
        self.z_speed.value = self.z_speed.max
        self.yaw_rate.value = min(self.yaw_rate.max, 30.0)
        self.wind_n.value = float(self.c.WIND_STEADY_NED[0])
        self.wind_e.value = float(self.c.WIND_STEADY_NED[1])
        self.wind_d.value = float(self.c.WIND_STEADY_NED[2])
        self.turb_pct.value = float(self.c.TURBULENCE_PCT)

    def _apply_live_limits(self):
        """Push dashboard slider limits into runtime config & flight computer."""
        self.c_run.PILOT_SPEED = float(self.xy_speed.value)
        self.ctrl.autoland_v = float(self.autoland_v.value)
        self.ctrl.g["PILOT_CLIMB_SPEED"] = float(self.z_speed.value)
        self.ctrl.g["YAW_RATE_MAX"] = float(np.radians(self.yaw_rate.value))

    def _mode_key(self):
        """Return raw mission key ('manual' or 'M1'..'M15') for the selected Mode dropdown label."""
        return self._mode_keys[self.mode.value]

    # ---- Simulation reset & step -----------------------------------------
    def reset(self):
        """Reset vehicle physics, controller state, timers, and wind RNG (keeps tuning sliders)."""
        name = self._mode_key()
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
            self.wind_n.value = round(float(ws[0]), 2)
            self.wind_e.value = round(float(ws[1]), 2)
            self.wind_d.value = round(float(ws[2]), 2)
            self.turb_pct.value = float(missions.MISSIONS[name].get("wind_intensity_pct", 0.0))

        self.wind = Wind(
            [self.wind_n.value, self.wind_e.value, self.wind_d.value],
            self.turb_pct.value, self.c_run.WIND_SEED,
            self.c_run.WIND_REF_HEIGHT_M, self.c_run.WIND_SHEAR_EXP, self.c_run.AGL_FLOOR_M,
        )
        self.rng = np.random.default_rng(missions.MISSIONS.get(name, {}).get("noise_seed", 0))
        self.armed = name != "manual"
        self.cmd = np.array([0.0, 0.0, x[2], 0.0, 0.0, 0.0])
        self.prev_cmd = self.cmd.copy()
        self.prev_x = self.state.x.copy()
        self.prev_wind = np.zeros(3)
        self.prev_rpm = self.state.omega * 30.0 / np.pi
        self.prev_thr = np.zeros(self.c.N)
        self.prev_air = np.zeros(3)
        self.k, self.armed_ticks, self.info = 0, 0, None
        self._cutoff_ticks = 0
        self.mission_log = None if name == "manual" else missions.Log()
        self.mission_done = False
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
        name = self._mode_key()
        self.prev_cmd = self.cmd.copy()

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
        self.wind.steady = np.array([self.wind_n.value, self.wind_e.value, self.wind_d.value], dtype=float)
        self.wind.intensity_pct = float(self.turb_pct.value)

        x_obs = self.state.x
        if name != "manual" and missions.MISSIONS[name]["kind"] == "noise_perturbation":
            m = missions.MISSIONS[name]
            stage = min(2, self.k // 1000)
            x_obs = missions._noisy_state(self.state.x, self.rng, m["noise_levels"][stage])

        throttle = self.ctrl.step(x_obs, self.state.v_batt, self.cmd, armed)
        hub_offsets = (plant.rotation_matrix(*self.state.x[3:6]) @ c.HUB_POS.T).T
        air = self.wind.step(-self.state.x[2], self.state.x[6:9], c.DT, hub_offsets_ned=hub_offsets)
        self.prev_air = air.mean(axis=0) if air.ndim == 2 else air

        self.prev_x = self.state.x.copy()
        if self.info is not None:
            self.prev_wind = self.info["wind"].copy()
            self.prev_rpm = self.info["rpm"].copy()
            self.prev_thr = self.info["throttle"].copy()
        self.state, self.info = plant.step(c, self.state, throttle, armed, air)
        self.k += 1
        if armed:
            self.armed_ticks += 1

        if name != "manual" and self.mission_log is not None and not self.mission_done:
            self.mission_log.add(
                t=self.k * c.DT, x=self.state.x, cmd=self.cmd, armed=armed,
                autoland=self.ctrl.autoland, cutoff=self.state.cutoff,
                throttle_cmd=throttle, tilt_cmd=self.ctrl.roll_pitch_cmd,
                **{n: self.info[n] for n in ("throttle", "rpm", "i_batt", "v_batt", "soc", "p_shaft", "p_elec", "wind")},
            )
            m = missions.MISSIONS[name]
            if m["kind"] == "autoland_endurance":
                self._cutoff_ticks = (self._cutoff_ticks + 1) if self.state.cutoff else 0
                finished = self._cutoff_ticks >= 100 or self.k >= m["ticks"]
            else:
                finished = self.k >= m["ticks"]
            if finished:
                chk = missions.check(c, name, self.mission_log.finish())
                self._set_mission_status(name, "pass" if all(chk.values()) else "fail")
                self.mission_done = True

    # ---- Rendering & telemetry -------------------------------------------
    def _update_wake(self, x):
        """Update the 53 wake handles (5 disk rings + 6*N funnel bands) inside atomic()."""
        c = self.c_run
        show = bool(self.show_wake.value)
        if not show:
            if self._wake_was_on:
                self.colorbar_panel.visible = False
                for d in self.disks:
                    d.visible = True
                for h in self.wake_disks:
                    h.visible = False
                for rings in self.wake_funnels:
                    for h in rings:
                        h.visible = False
                self._wake_was_on = False
            return

        if not self._wake_was_on:
            self.colorbar_panel.visible = True
            for d in self.disks:
                d.visible = False
            for h in self.wake_disks:
                h.visible = True
            self._wake_was_on = True

        vmax = 1.8 * c.V_HOVER_IND
        v_thresh = float(self.wake_thresh.value)
        omega = self.state.omega
        lam = self.state.lam
        lam_int = self.info["lam_int"]
        R_rot = plant.rotation_matrix(*x[3:6])
        body_vel = R_rot.T @ (x[6:9] - self.prev_air)
        wf = inflow.wind_frame(c, body_vel, x[9:12], omega)

        # 1. On-disk inflow heatmaps (total v_i + v_int across 5 radial x 24 azimuth cells)
        cos_p, sin_p = np.cos(self._wake_psi), np.sin(self._wake_psi)
        dx_u = cos_p[None, :]                 # Body +x forward unit direction in /drone
        dy_u = -sin_p[None, :]                # Viser y-left -> Body FRD y-right = -sin(psi)
        x_aft_u = -(dx_u * wf["ex_x"][:, None] + dy_u * wf["ex_y"][:, None])
        y_adv_u = -(dx_u * (wf["spin"] * wf["er_x"])[:, None] + dy_u * (wf["spin"] * wf["er_y"])[:, None])
        lam0_t = (lam[:, 0] + lam_int[:, 0])[:, None]
        lams_t = (lam[:, 1] + lam_int[:, 1])[:, None]
        lamc_t = (lam[:, 2] + lam_int[:, 2])[:, None]
        v_tip = np.where(omega >= 1.0, wf["v_tip"], 0.0)[:, None]

        for ir, h in enumerate(self.wake_disks):
            r_mid = (ir + 0.5) / WAKE_NR
            v_cell = v_tip * (lam0_t + r_mid * (lams_t * y_adv_u + lamc_t * x_aft_u))
            h.batched_colors = _wake_colormap(np.maximum(v_cell, 0.0).ravel(), vmax)

        # 2. Skewed wake funnels down to v_thresh (up to WAKE_MAX_DIST_R)
        z_samples = np.linspace(0.05, c.WAKE_MAX_DIST_R, 20)
        chi = np.arctan2(wf["mu"], np.maximum(lam[:, 0], 1e-3))
        phi_c = np.linspace(0.0, 2.0 * np.pi, WAKE_CIRC, endpoint=False)
        cc, sc = np.cos(phi_c), np.sin(phi_c)

        for i in range(c.N):
            if omega[i] < 1.0:
                for h in self.wake_funnels[i]:
                    h.visible = False
                continue

            z_top = -c.HUB_POS[i, 2]

            # Trace rotor i's skewed centerline to find cutoff depth where |v_ind| <= v_thresh
            tan_c = np.tan(chi[i])
            ex_x, ex_y = wf["ex_x"][i], wf["ex_y"][i]
            er_x, er_y, sp = wf["er_x"][i], wf["er_y"][i], wf["spin"][i]
            pts_line = np.column_stack([
                c.HUB_X[i] - z_samples * tan_c * c.R * ex_x,
                c.HUB_Y[i] - z_samples * tan_c * c.R * ex_y,
                c.HUB_POS[i, 2] + z_samples * c.R,
            ])
            vel_line = inflow.offdisk_velocity(
                c, lam, body_vel, x[9:12], omega, pts_line, wf=wf, return_per_rotor=True
            )[i, :, 2]
            below = np.flatnonzero(vel_line < v_thresh)
            if len(below) == 0:
                z_cut = c.WAKE_MAX_DIST_R
            elif below[0] == 0:
                z_cut = 0.25
            else:
                k0 = below[0] - 1
                v0, v1 = vel_line[k0], vel_line[k0 + 1]
                frac = (v0 - v_thresh) / max(v0 - v1, 1e-6)
                z_cut = float(z_samples[k0] + frac * (z_samples[k0 + 1] - z_samples[k0]))

            z_rings = np.linspace(0.0, z_cut, WAKE_RINGS + 1)
            r_rings = c.R / np.sqrt(1.0 + z_rings / np.sqrt(z_rings ** 2 + 1.0))
            pts_rings = np.column_stack([
                c.HUB_X[i] - z_rings * tan_c * c.R * ex_x,
                c.HUB_Y[i] - z_rings * tan_c * c.R * ex_y,
                c.HUB_POS[i, 2] + z_rings * c.R,
            ])
            v_rings = np.maximum(
                inflow.offdisk_velocity(
                    c, lam, body_vel, x[9:12], omega, pts_rings, wf=wf, return_per_rotor=True
                )[i, :, 2],
                0.0,
            )

            # Build ring vertices in /drone z-up frame: (x_frd, -y_frd, z_top - z_dn*R)
            ring_xyz = []
            for zr, rr in zip(z_rings, r_rings):
                cx = c.HUB_X[i] - zr * tan_c * c.R * ex_x
                cy = c.HUB_Y[i] - zr * tan_c * c.R * ex_y
                vx = cx - rr * (cc * ex_x + sc * sp * er_x)
                vy_frd = cy - rr * (cc * ex_y + sc * sp * er_y)
                vz_viser = np.full(WAKE_CIRC, z_top - zr * c.R)
                ring_xyz.append(np.column_stack([vx, -vy_frd, vz_viser]).astype(np.float32))

            mid_rgb = _wake_colormap(0.5 * (v_rings[:-1] + v_rings[1:]), vmax)
            for k, h in enumerate(self.wake_funnels[i]):
                h.visible = True
                h.vertices = np.vstack([ring_xyz[k], ring_xyz[k + 1]])
                h.color = (int(mid_rgb[k, 0]), int(mid_rgb[k, 1]), int(mid_rgb[k, 2]))

    def draw_frame(self, part, frame_dt, rate, fps):
        """60 Hz atomic update: aircraft, blades, target cube, wind arrow, wake, bars, and timers."""
        x = blend(self.prev_x, self.state.x, part)
        cmd_i = self.prev_cmd + part * (self.cmd - self.prev_cmd)
        rpm_i = self.prev_rpm + part * (self.info["rpm"] - self.prev_rpm)
        thr_i = self.prev_thr + part * (self.info["throttle"] - self.prev_thr)
        wind_i = self.prev_wind + part * (self.info["wind"] - self.prev_wind)
        t_now = (self.k - 1 + part) * self.c.DT

        self.angle = getattr(self, "angle", np.zeros(self.c.N))
        self.angle += self.c.ROTOR_DIR * rpm_i * np.pi / 30 * frame_dt / 40
        p, psi = to_view(x[:3]), x[5]
        w_view = to_view(wind_i)
        tail = p + np.array([0.0, 0.0, 1.0])

        with self.server.atomic():
            self.grid.position = (GRID_STEP * round(p[0] / GRID_STEP), GRID_STEP * round(p[1] / GRID_STEP), 0.0)
            cos, sin = np.cos(psi), np.sin(psi)
            self.world.wxyz = (np.cos(psi / 2), 0, 0, np.sin(psi / 2))
            self.world.position = -np.array([cos * p[0] - sin * p[1], sin * p[0] + cos * p[1], p[2]])
            self.body.position = (0.0, 0.0, 0.0)
            self.body.wxyz = quat(x[3], x[4], 0.0)
            for i, blade in enumerate(self.blades):
                blade.wxyz = (np.cos(self.angle[i] / 2), 0, 0, np.sin(self.angle[i] / 2))
            self.target.position = to_view(cmd_i[:3])

            if np.linalg.norm(w_view) > 0.2:
                self.wind_arrows = self.server.scene.add_arrows(
                    "/world/wind", np.array([[tail, tail + 0.3 * w_view]]), (0, 170, 200)
                )
            elif self.wind_arrows is not None:
                self.wind_arrows.remove()
                self.wind_arrows = None

            self._update_wake(x)
            self.draw_text(x, self.info, rpm_i, thr_i, rate, fps, rate * self.c.DT, t_now)
        self.server.flush()

    def draw_text(self, x, info, rpm_i, thr_i, rate, fps, rtf, t_now):
        name = self._mode_key()
        t_armed = self.armed_ticks * self.c.DT
        state_lbl = "AUTOLAND" if self.ctrl.autoland else ("ARMED" if self.armed else "DISARMED")
        if self.state.cutoff:
            state_lbl = "BATT CUTOFF"

        if name == "manual":
            progress_html = ""
            self.right_timer.content = (
                f"<div style='font:12px/1.4 monospace;padding:4px 8px;background:#8882;border-radius:4px'>"
                f"<b>{state_lbl}</b><br>Sim time: {t_now:.1f} s &nbsp;|&nbsp; Armed: {t_armed:.1f} s</div>"
            )
        else:
            m = missions.MISSIONS[name]
            total_s = m["ticks"] * self.c.DT
            done = (self.k >= m["ticks"]) or (m["kind"] == "autoland_endurance" and self.state.cutoff)
            if m["kind"] == "autoland_endurance":
                mission_tag = "<span style='color:#22a06b'>COMPLETE</span>" if done else "RUNNING (until cutoff)"
                progress_html = ""
                time_info = f"Sim time: {t_now:.1f} s &nbsp;|&nbsp; {mission_tag}"
            else:
                pct = min(100.0, 100.0 * self.k / max(1, m["ticks"]))
                mission_tag = "<span style='color:#22a06b'>COMPLETE</span>" if done else "RUNNING"
                bar_col = "#22a06b" if done else "#2a7de1"
                time_info = f"Sim: {min(t_now, total_s):.1f}/{total_s:.1f} s ({pct:.0f}%) &nbsp;|&nbsp; {mission_tag}"
                progress_html = (
                    f"<div style='background:#8883;height:6px;border-radius:3px;margin:4px 0 2px'>"
                    f"<div style='width:{pct:.1f}%;height:6px;border-radius:3px;background:{bar_col}'></div></div>"
                )
            self.right_timer.content = (
                f"<div style='font:12px/1.4 monospace;padding:4px 8px;background:#8882;border-radius:4px'>"
                f"<b>{name}</b> ({state_lbl})<br>{time_info}{progress_html}</div>"
            )

        self.stats.content = (
            f"<div style='font:11.5px/1.45 monospace'>"
            f"Pos: N {x[0]:6.1f} &nbsp;E {x[1]:6.1f} &nbsp;Alt {-x[2]:5.1f} m<br>"
            f"Vel: XY {np.hypot(x[6], x[7]):5.2f} &nbsp;Up {-x[8]:+5.2f} m/s<br>"
            f"Bat: {info['v_batt']:4.1f} V &nbsp;{info['i_batt']:5.1f} A &nbsp;({100 * info['soc']:.0f}% SOC)<br>"
            f"<span style='color:#888'>Sim: {rate:.0f} Hz (x{rtf:.2f} RT) · {fps:.0f} fps</span>"
            f"</div>"
        )
        self.rpm_bars.content = bars("rpm", rpm_i, 10000, "{:.0f}")
        self.thr_bars.content = bars("throttle", thr_i, 1.0, "{:.2f}")

    def draw_plots(self):
        """10 Hz update for flight trail and Euler time-series uplot."""
        x = self.state.x
        p = to_view(x[:3])
        self.trail.append(p)
        if len(self.trail) > 1:
            pts = np.array(self.trail)
            self.trail_handle = self.server.scene.add_line_segments(
                "/world/trail", np.stack([pts[:-1], pts[1:]], axis=1), (120, 120, 200), thickness=0.02
            )
        roll_d, pitch_d = np.degrees(x[3:5])
        yaw_d = (np.degrees(x[5]) + 180.0) % 360.0 - 180.0
        self.plot_data.append((self.k * self.c.DT, roll_d, pitch_d, yaw_d))
        if len(self.plot_data) > 1:
            self.euler_plot.data = tuple(np.array(col) for col in zip(*self.plot_data))

    # ---- Real-time loop ---------------------------------------------------
    def run(self):
        c = self.c
        next_time = last_draw = stat_time = next_frame = next_plot = time.perf_counter()
        steps = frames = 0
        rate = fps = 0.0
        while True:
            now = time.perf_counter()
            if self._pending_apply is not None:
                c_new, g_path, g_data, note = self._pending_apply
                self._pending_apply = None
                if c_new is not None:
                    self.c = c_new
                    self._config_mtimes = self._read_config_mtimes()
                self.gains_path = g_path
                self.gains = g_data
                self._on_alpha_change()
                self._refresh_sha_banner()
                self._opt_progress = ("done", 1.0, note)
                self._opt_dirty = True
            if self._opt_dirty:
                self._opt_dirty = False
                self.opt_progress_html.content = _opt_progress_html(*self._opt_progress)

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
                    self.draw_frame(part, 0.0 if self.paused else elapsed, rate, fps)
                    frames += 1

            if self.info is not None and now >= next_plot:
                next_plot = now + 1 / PLOT_HZ
                self.draw_plots()

            if now - stat_time >= 1.0:
                rate, fps = steps / (now - stat_time), frames / (now - stat_time)
                steps = frames = 0
                stat_time = now
                self._check_config_reload()

            wake = min(next_time, next_frame)
            time.sleep(max(0.0, min(0.002, wake - time.perf_counter())))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--aircraft", default=str(config.DEFAULT_AIRCRAFT))
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    c = config.load(a.aircraft)
    gains_path = config.ROOT / "gains" / f"{c.NAME}.json"
    gains = load_gains(gains_path, c)
    print(f"Open http://localhost:{a.port}   (Ctrl+C to stop)")
    try:
        App(c, gains, a.port, aircraft_path=a.aircraft, gains_path=gains_path).run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
