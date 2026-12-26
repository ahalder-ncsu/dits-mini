"""Live 3D browser simulator and flight telemetry dashboard.

Run:  python -m visualize.simulate
Then open http://localhost:8080
"""
import argparse
import copy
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
from visualize import make_plots
from visualize.input_devices import Inputs
from visualize.viewer_keys import start_server

FPS = 60                     # 3D scene, bars, target, wind arrow, and timer update rate [Hz]
WAKE_HZ = 20                 # Wake mesh & contour update rate [Hz] (aerodynamic timescale)
PLOT_HZ = 10                 # Euler uplot & flight trail rate [Hz] (heavier browser redraws)
GRID_STEP = 5.0              # Ground grid snaps in whole sections [m]
DOUBLE_CLICK_S = 0.4
STICK_LEAD_LIMIT = 2.0       # Max distance manual setpoint leads aircraft [m]
WAKE_NR, WAKE_NA = 12, 36     # On-disk inflow heatmap resolution (radial x azimuth)
WAKE_RINGS, WAKE_CIRC = 6, 16  # Skewed wake funnel resolution (axial bands x circumferential)
WAKE_CONTOUR_BANDS = 16        # 15 interior iso-velocity contour levels across [0, vmax]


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


def _srgb_to_linear_u8(rgb_u8):
    """Convert sRGB uint8 [0..255] to linear-RGB uint8 for Three.js InstancedMesh2.setColorAt()."""
    s = rgb_u8.astype(float) / 255.0
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    return np.clip(np.round(lin * 255.0), 0, 255).astype(np.uint8)


def _wake_vmax(c):
    """Nice upper bound [m/s] for the wake colorbar & contour levels."""
    raw = 1.8 * float(c.V_HOVER_IND)
    return float(np.ceil(raw)) if raw >= 4.0 else raw


def _wake_colormap(vals, vmax, linear=False):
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
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    return _srgb_to_linear_u8(rgb) if linear else rgb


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
    """Build compact HTML colorbar matching _wake_colormap over [0, vmax] with contour & cutoff ticks."""
    pct = float(np.clip(100.0 * v_thresh / max(vmax, 1e-6), 0.0, 100.0))
    grad = "linear-gradient(90deg, rgb(30,70,210) 0%, rgb(0,190,230) 25%, rgb(50,210,90) 50%, rgb(245,210,40) 75%, rgb(235,55,45) 100%)"
    ticks = "".join(f"<span>{0.25 * k * vmax:.1f}</span>" for k in range(5))
    contour_marks = "".join(
        f"<div style='position:absolute;left:{100.0 * k / WAKE_CONTOUR_BANDS:.3f}%;"
        f"top:{'0' if k % 4 == 0 else '55%'};bottom:0;width:{'1.5px' if k % 4 == 0 else '1px'};"
        f"background:rgba(15,15,15,{'0.85' if k % 4 == 0 else '0.55'})'></div>"
        for k in range(1, WAKE_CONTOUR_BANDS)
    )
    dv = vmax / WAKE_CONTOUR_BANDS
    return (
        f"<div style='font:11px/1.3 monospace;padding:2px 4px'>"
        f"<div style='display:flex;justify-content:space-between;margin-bottom:3px'>"
        f"<b>Inflow / wake |v| [m/s]</b><span>cutoff: {v_thresh:.2f}</span></div>"
        f"<div style='position:relative;height:14px;border-radius:3px;background:{grad};border:1px solid #4446'>"
        f"{contour_marks}"
        f"<div style='position:absolute;left:{pct:.1f}%;top:-2px;bottom:-2px;width:2px;background:#fff;"
        f"box-shadow:0 0 2px #000'></div></div>"
        f"<div style='display:flex;justify-content:space-between;margin-top:2px;color:#aaa'>{ticks}</div>"
        f"<div style='color:#999;font-size:10px;margin-top:1px'>contours: {dv:.2f} m/s (bold: {4 * dv:.1f} m/s)</div>"
        f"</div>"
    )


def _rotor_rim_segments(c):
    """Precompute circular rim line segments (top & bottom of opaque wake disks) in /drone."""
    n_seg = 48
    ang = np.linspace(0.0, 2.0 * np.pi, n_seg + 1)
    cx, cy = c.R * np.cos(ang), c.R * np.sin(ang)
    segs = []
    for i in range(c.N):
        hx, hy, hz = float(c.HUB_X[i]), -float(c.HUB_Y[i]), -float(c.HUB_POS[i, 2]) + 0.001
        for dz in (-0.0008, 0.0008):
            p0 = np.column_stack([hx + cx[:-1], hy + cy[:-1], np.full(n_seg, hz + dz)])
            p1 = np.column_stack([hx + cx[1:], hy + cy[1:], np.full(n_seg, hz + dz)])
            segs.append(np.stack([p0, p1], axis=1))
    return np.concatenate(segs, axis=0).astype(np.float32)


def _build_wake_meshes(server, c):
    """Prebuild opaque disk-heatmap rings, contour/rim lines, and 6*N skewed funnel bands."""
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
            batched_colors=colors_init, opacity=None, flat_shading=True, side="double",
            cast_shadow=False, receive_shadow=False, visible=False,
        )
        disk_handles.append(h)

    dummy_seg = np.zeros((1, 2, 3), dtype=np.float32)
    rim_handle = scene.add_line_segments(
        "/drone/wake_rims", _rotor_rim_segments(c), (20, 20, 20),
        thickness=0.006, visible=False,
    )
    contour_major = scene.add_line_segments(
        "/drone/wake_contours_major", dummy_seg, (10, 10, 10),
        thickness=0.009, visible=False,
    )
    contour_minor = scene.add_line_segments(
        "/drone/wake_contours_minor", dummy_seg, (30, 30, 30),
        thickness=0.004, visible=False,
    )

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

    return disk_handles, (rim_handle, contour_major, contour_minor), funnel_handles, psi_a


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


def _controller_confirm_html(gains_path, gains, status="Active controller"):
    """Render confirmation badge showing which controller file & SHA are currently loaded."""
    fname = gains_path.name if gains_path is not None else "unknown"
    ctrl_sha = str(gains.get("hash", "missing"))
    is_confirmed = status.lower().startswith("confirmed")
    bg = "#1a7f3726" if is_confirmed else "#8882"
    border = "#22a06b" if is_confirmed else "#6666"
    title_col = "#22a06b" if is_confirmed else "#ccc"
    return (
        f"<div style='font:11px/1.4 monospace;padding:6px 8px;border-radius:4px;"
        f"background:{bg};border:1px solid {border};margin-top:4px'>"
        f"<b style='color:{title_col}'>{status}</b><br>"
        f"Using: <code>{fname}</code> (hash <code>{ctrl_sha}</code>)"
        f"</div>"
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
        self._plotting_missions = False
        self._dialog_open = False
        self._pending_apply = None
        self._pending_missions = None
        self._opt_progress = ("idle", 0.0, "Idle")
        self._opt_dirty = False
        self._mission_progress_txt = ""
        self._mission_progress_dirty = False
        self._last_mode = "manual"
        self._manual_tuning = None
        self.live_mission_result = None
        self._state_lock = threading.Lock()
        self._last_tick_time = time.perf_counter()
        self._next_wake_draw = 0.0
        self._sim_rate = 0.0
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
        self.wake_disks, self.wake_contours, self.wake_funnels, self._wake_psi = _build_wake_meshes(self.server, self.c)
        self._wake_was_on = False
        self.target = s.add_box("/world/target", (40, 200, 90), (0.15, 0.15, 0.15), opacity=0.6)
        self.trail = deque(maxlen=150)
        self.trail_handle = s.add_line_segments(
            "/world/trail", np.zeros((1, 2, 3), dtype=np.float32), (120, 120, 200),
            thickness=0.02, visible=False,
        )
        self.wind_arrows = s.add_arrows(
            "/world/wind", np.zeros((1, 2, 3), dtype=np.float32), (0, 170, 200), visible=False,
        )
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
    def build_gui(self):
        g = self.server.gui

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
        with g.add_folder("Controller SHA"):
            self.sha_html = g.add_html(_sha_status_html(self.c, self.gains, self.gains_path))

        with g.add_folder("Controller Gains"):
            self.controller_buttons = g.add_button_group("Controller", ("Make", "Load"))
            self.opt_progress_html = g.add_html(_opt_progress_html("idle", 0.0, "Idle"))
            self.controller_confirm_html = g.add_html(_controller_confirm_html(self.gains_path, self.gains))

        with g.add_folder("Flight computer"):
            self._mission_status = {}
            self._mode_keys = {}
            self._updating_mode = False
            self._rebuild_mode_options()
            self.mode = g.add_dropdown("Mode", tuple(self._mode_keys))
            self.gen_missions_button = g.add_button("Generate mission plots", color="green")
            self.mission_plot_html = g.add_html("")
            self.arm_button = g.add_button("Arm / disarm (space)")
            self.pause_button = g.add_button("Pause", color="blue")
            self.reset_button = g.add_button("Reset vehicle (R)")
            self.reset_tuning_button = g.add_button("Reset tuning defaults")
            self.alpha = g.add_slider("Alpha", 0.0, 1.0, 0.05, float(self.c.ALPHA))
            self.autoland_v = g.add_slider("Autoland pack V", round(float(self.c.V_MIN), 1),
                                           round(float(self.c.V_NOM), 1), 0.2, float(self.c.V_AUTOLAND))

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

        self.paused = False
        self.colorbar_panel = g.add_panel(visible=False)
        with self.colorbar_panel.add_tab("Wake scale"):
            self.colorbar_html = g.add_html(_colorbar_html(_wake_vmax(self.c), float(self.wake_thresh.value)))
        self.colorbar_panel.float(x=16, y=-16, width=320)
        self.wake_thresh.on_update(
            lambda _: setattr(self.colorbar_html, "content", _colorbar_html(_wake_vmax(self.c), float(self.wake_thresh.value)))
        )

        self.server.gui.main_panel.dock_right()
        self.gen_missions_button.on_click(lambda _: self._on_generate_missions())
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

    def _apply_mission_statuses(self, statuses):
        """Replace mission pass/fail dropdown badges (pass/fail/--) without resetting the sim."""
        self._mission_status = dict(statuses)
        cur_key = self._mode_key()
        self._rebuild_mode_options()
        self._updating_mode = True
        try:
            self.mode.options = tuple(self._mode_keys)
            self.mode.value = self._key_to_label[cur_key]
        finally:
            self._updating_mode = False

    def _on_generate_missions(self):
        """Run full M1-M15 benchmark suite at alpha=0.5 in background and fill dropdown badges."""
        if self._plotting_missions or self._optimizing:
            return
        self._plotting_missions = True
        self.gen_missions_button.disabled = True
        self._mission_progress_txt = "<div style='font:11px monospace;color:#2a7de1'>Starting mission suite...</div>"
        self._mission_progress_dirty = True
        c_snap = copy.copy(self.c)
        g_snap = copy.deepcopy(self.gains)
        threading.Thread(target=self._run_mission_plots, args=(c_snap, g_snap), daemon=True).start()

    def _run_mission_plots(self, c_snap, g_snap):
        def on_prog(frac, note):
            self._mission_progress_txt = f"<div style='font:11px monospace;color:#2a7de1'>{note} ({100.0 * frac:.0f}%)</div>"
            self._mission_progress_dirty = True

        try:
            out = make_plots.results_folder()
            statuses = make_plots.all_plots(c_snap, g_snap, out, progress=on_prog)
            rel = out.relative_to(config.ROOT)
            self._pending_missions = (statuses, f"<div style='font:11px monospace;color:#22a06b'>Saved all plots -> {rel}</div>")
        except Exception as exc:
            self._mission_progress_txt = f"<div style='font:11px monospace;color:#ef4444'>Mission plots failed: {exc}</div>"
            self._mission_progress_dirty = True
        finally:
            self._plotting_missions = False

    def _toggle_pause(self):
        self.paused = not self.paused
        self.pause_button.label = "Paused" if self.paused else "Pause"
        self.pause_button.color = "gray" if self.paused else "blue"

    def _on_alpha_change(self):
        """Update gains directly from Alpha."""
        if hasattr(self, "ctrl"):
            self.ctrl.g = gains_at(self.gains, self.alpha.value)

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
        if self._optimizing or self._plotting_missions or self._dialog_open:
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
            self._pending_apply = ("load", None, chosen, loaded, f"Loaded {chosen.name} (active)")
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
            self._pending_apply = (
                "make", c_opt, chosen_path, gains,
                f"Made & loaded {chosen_path.name} (active) · plots -> {rel_folder}",
            )
        except Exception as exc:
            self._opt_progress = ("error", 0.0, f"Optimize failed: {exc}")
            self._opt_dirty = True
        finally:
            self._optimizing = False

    def reset_tuning(self):
        """Reset all tuning/limit parameters to default aircraft values (in manual mode)."""
        if self._mode_key() != "manual":
            return
        self.alpha.value = float(self.c.ALPHA)
        self._on_alpha_change()
        self.autoland_v.value = float(self.c.V_AUTOLAND)
        self.wind_n.value = float(self.c.WIND_STEADY_NED[0])
        self.wind_e.value = float(self.c.WIND_STEADY_NED[1])
        self.wind_d.value = float(self.c.WIND_STEADY_NED[2])
        self.turb_pct.value = float(self.c.TURBULENCE_PCT)

    def _apply_live_limits(self):
        """Push dashboard autoland voltage into flight computer."""
        self.ctrl.autoland_v = float(self.autoland_v.value)

    def _sync_mode_locks(self, name):
        """Lock/grey-out tuners & arm button in mission mode; restore manual values when leaving."""
        in_mission = name != "manual"
        if in_mission and self._last_mode == "manual":
            self._manual_tuning = dict(
                alpha=float(self.alpha.value),
                autoland_v=float(self.autoland_v.value),
                wind_n=float(self.wind_n.value),
                wind_e=float(self.wind_e.value),
                wind_d=float(self.wind_d.value),
                turb_pct=float(self.turb_pct.value),
            )
        elif not in_mission and self._last_mode != "manual" and self._manual_tuning is not None:
            for attr, val in self._manual_tuning.items():
                getattr(self, attr).value = val
            self._manual_tuning = None

        if in_mission:
            m = missions.MISSIONS[name]
            ws = m.get("wind_steady", [0.0, 0.0, 0.0])
            self.alpha.value = 0.5
            self.autoland_v.value = float(self.c.V_AUTOLAND)
            self.wind_n.value = round(float(ws[0]), 2)
            self.wind_e.value = round(float(ws[1]), 2)
            self.wind_d.value = round(float(ws[2]), 2)
            self.turb_pct.value = float(m.get("wind_intensity_pct", 0.0))

        for ctrl in (self.alpha, self.autoland_v, self.wind_n, self.wind_e, self.wind_d,
                     self.turb_pct, self.arm_button, self.reset_tuning_button):
            ctrl.disabled = in_mission
        self._last_mode = name

    def _mode_key(self):
        """Return raw mission key ('manual' or 'M1'..'M15') for the selected Mode dropdown label."""
        return self._mode_keys[self.mode.value]

    # ---- Simulation reset & step -----------------------------------------
    def reset(self):
        """Reset vehicle physics, controller state, timers, and wind RNG."""
        name = self._mode_key()
        self._sync_mode_locks(name)
        self.c_run = copy.copy(self.c)
        self.c_run.ESC_SCALE = np.array(self.c.ESC_SCALE, dtype=float).copy()

        m = missions.MISSIONS.get(name, {})
        ground = name == "manual" or bool(m.get("ground_start"))
        x = np.zeros(12)
        if not ground:
            x[2] = float(m.get("init_z", -10.0))
        self.state = plant.initial_state(
            self.c_run, x=x,
            omega=None if ground else missions.hover_omega(self.c_run),
            dod=self.c_run.DOD_FULL,
        )
        self.ctrl = Controller(self.c_run, gains_at(self.gains, self.alpha.value))
        self._apply_live_limits()

        self.wind = Wind(
            [self.wind_n.value, self.wind_e.value, self.wind_d.value],
            self.turb_pct.value, self.c_run.WIND_SEED,
            self.c_run.WIND_REF_HEIGHT_M, self.c_run.WIND_SHEAR_EXP, self.c_run.AGL_FLOOR_M,
        )
        self.rng = np.random.default_rng(m.get("noise_seed", 0))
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
        self.live_mission_result = None
        self.trail.clear()
        self.trail_handle.visible = False
        self.plot_data.clear()
        self._next_wake_draw = 0.0

    def manual_command(self, stick):
        x, dt = self.state.x, self.c_run.DT
        if not self.armed:
            self.cmd = np.array([x[0], x[1], x[2], 0.0, 0.0, x[5]])
            return
        xy_spd = self.ctrl.g.get("XY_SPEED_MAX", self.c_run.PILOT_SPEED)
        z_spd = self.ctrl.g.get("Z_SPEED_MAX", self.ctrl.g["PILOT_CLIMB_SPEED"])
        f, r = stick["forward"] * xy_spd, stick["right"] * xy_spd
        vn = f * np.cos(x[5]) - r * np.sin(x[5])
        ve = f * np.sin(x[5]) + r * np.cos(x[5])
        self.cmd[3:5] = vn, ve
        self.cmd[0:2] += np.array([vn, ve]) * dt
        self.cmd[0:2] = x[0:2] + np.clip(self.cmd[0:2] - x[0:2], -STICK_LEAD_LIMIT, STICK_LEAD_LIMIT)
        self.cmd[2] = min(0.0, self.cmd[2] - stick["up"] * z_spd * dt)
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

        x_obs = self.state.x if name == "manual" else missions.observe_state(missions.MISSIONS[name], self.state.x, self.k, self.rng)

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
            missions.log_step(self.mission_log, self.k * c.DT, self.state, self.cmd, armed, self.ctrl, throttle, self.info)
            m = missions.MISSIONS[name]
            if m["kind"] == "autoland_endurance":
                self._cutoff_ticks = (self._cutoff_ticks + 1) if self.state.cutoff else 0
                finished = self._cutoff_ticks >= 100 or self.k >= m["ticks"]
            else:
                finished = self.k >= m["ticks"]
            if finished:
                chk = missions.check(c, name, self.mission_log.finish())
                self.live_mission_result = "PASS" if all(chk.values()) else "FAIL"
                self.mission_done = True

    # ---- Rendering & telemetry -------------------------------------------
    def _snapshot(self):
        """Copy minimal simulation state under lock for lock-free 60 Hz rendering."""
        with self._state_lock:
            if self.info is None:
                return None
            return dict(
                c_run=self.c_run,
                prev_x=self.prev_x.copy(),
                x=self.state.x.copy(),
                prev_cmd=self.prev_cmd.copy(),
                cmd=self.cmd.copy(),
                prev_rpm=self.prev_rpm.copy(),
                rpm=self.info["rpm"].copy(),
                prev_thr=self.prev_thr.copy(),
                thr=self.info["throttle"].copy(),
                prev_wind=self.prev_wind.copy(),
                wind=self.info["wind"].copy(),
                prev_air=self.prev_air.copy(),
                v_batt=float(self.info["v_batt"]),
                i_batt=float(self.info["i_batt"]),
                soc=float(self.info["soc"]),
                lam=self.state.lam.copy(),
                lam_int=self.info["lam_int"].copy(),
                omega=self.state.omega.copy(),
                k=self.k,
                armed=self.armed,
                armed_ticks=self.armed_ticks,
                autoland=self.ctrl.autoland,
                cutoff=self.state.cutoff,
                live_mission_result=self.live_mission_result,
                xy_lim=float(self.ctrl.g.get("XY_SPEED_MAX", self.c_run.PILOT_SPEED)),
                z_lim=float(self.ctrl.g.get("Z_SPEED_MAX", self.ctrl.g["PILOT_CLIMB_SPEED"])),
                yaw_lim=float(np.degrees(self.ctrl.g["YAW_RATE_MAX"])),
                last_tick_time=self._last_tick_time,
                sim_rate=self._sim_rate,
            )

    def _update_wake(self, x, snap=None):
        """Update opaque disk heatmaps, contour/rim lines, and 6*N funnel bands inside atomic()."""
        c = snap["c_run"] if snap is not None else self.c_run
        show = bool(self.show_wake.value)
        rim_h, major_h, minor_h = self.wake_contours
        if not show:
            if self._wake_was_on:
                self.colorbar_panel.visible = False
                for d in self.disks:
                    d.visible = True
                for h in self.wake_disks:
                    h.visible = False
                rim_h.visible = False
                major_h.visible = False
                minor_h.visible = False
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
            rim_h.visible = True
            self._wake_was_on = True

        vmax = _wake_vmax(c)
        v_thresh = float(self.wake_thresh.value)
        omega = snap["omega"] if snap is not None else self.state.omega
        lam = snap["lam"] if snap is not None else self.state.lam
        lam_int = snap["lam_int"] if snap is not None else self.info["lam_int"]
        prev_air = snap["prev_air"] if snap is not None else self.prev_air
        R_rot = plant.rotation_matrix(*x[3:6])
        body_vel = R_rot.T @ (x[6:9] - prev_air)
        wf = inflow.wind_frame(c, body_vel, x[9:12], omega)

        # 1. On-disk opaque inflow heatmaps (total v_i + v_int across WAKE_NR x WAKE_NA cells)
        cos_p, sin_p = np.cos(self._wake_psi), np.sin(self._wake_psi)
        dx_u = cos_p[None, :]                 # Body +x forward unit direction in /drone
        dy_u = -sin_p[None, :]                # Viser y-left -> Body FRD y-right = -sin(psi)
        sp_er_x = wf["spin"] * wf["er_x"]
        sp_er_y = wf["spin"] * wf["er_y"]
        x_aft_u = -(dx_u * wf["ex_x"][:, None] + dy_u * wf["ex_y"][:, None])
        y_adv_u = -(dx_u * sp_er_x[:, None] + dy_u * sp_er_y[:, None])
        lam0_t = (lam[:, 0] + lam_int[:, 0])[:, None]
        lams_t = (lam[:, 1] + lam_int[:, 1])[:, None]
        lamc_t = (lam[:, 2] + lam_int[:, 2])[:, None]
        v_tip = np.where(omega >= 1.0, wf["v_tip"], 0.0)[:, None]

        for ir, h in enumerate(self.wake_disks):
            r_mid = (ir + 0.5) / WAKE_NR
            v_cell = v_tip * (lam0_t + r_mid * (lams_t * y_adv_u + lamc_t * x_aft_u))
            h.batched_colors = _wake_colormap(np.maximum(v_cell, 0.0).ravel(), vmax, linear=True)

        # 1b. Exact iso-velocity contour chords on each rotor disk (matching colorbar ticks)
        v0 = v_tip[:, 0] * lam0_t[:, 0]
        gx = -v_tip[:, 0] * (lamc_t[:, 0] * wf["ex_x"] + lams_t[:, 0] * sp_er_x)
        gy = v_tip[:, 0] * (lamc_t[:, 0] * wf["ex_y"] + lams_t[:, 0] * sp_er_y)
        major_segs, minor_segs = [], []
        levels = np.linspace(0.0, vmax, WAKE_CONTOUR_BANDS + 1)[1:-1]
        for i in range(c.N):
            if omega[i] < 1.0:
                continue
            g_mag = float(np.hypot(gx[i], gy[i]))
            if g_mag <= 1e-4:
                continue
            ux, uy = float(gx[i] / g_mag), float(gy[i] / g_mag)
            tx, ty = -uy, ux
            hx, hy, hz = float(c.HUB_X[i]), -float(c.HUB_Y[i]), -float(c.HUB_POS[i, 2]) + 0.001
            for k_lvl, lvl in enumerate(levels, start=1):
                d = (float(lvl) - float(v0[i])) / g_mag
                if abs(d) >= 0.995:
                    continue
                h_ch = float(np.sqrt(1.0 - d * d))
                p1x = hx + c.R * (d * ux - h_ch * tx)
                p1y = hy + c.R * (d * uy - h_ch * ty)
                p2x = hx + c.R * (d * ux + h_ch * tx)
                p2y = hy + c.R * (d * uy + h_ch * ty)
                target_list = major_segs if (k_lvl % 4 == 0) else minor_segs
                for dz in (-0.0008, 0.0008):
                    target_list.append([[p1x, p1y, hz + dz], [p2x, p2y, hz + dz]])
        if major_segs:
            major_h.points = np.asarray(major_segs, dtype=np.float32)
            major_h.visible = True
        else:
            major_h.visible = False
        if minor_segs:
            minor_h.points = np.asarray(minor_segs, dtype=np.float32)
            minor_h.visible = True
        else:
            minor_h.visible = False

        # 2. Skewed wake funnels down to v_thresh (2 batched offdisk_velocity calls across all active rotors)
        z_samples = np.linspace(0.05, c.WAKE_MAX_DIST_R, 20)
        chi = np.arctan2(wf["mu"], np.maximum(lam[:, 0], 1e-3))
        tan_chi = np.tan(chi)
        phi_c = np.linspace(0.0, 2.0 * np.pi, WAKE_CIRC, endpoint=False)
        cc, sc = np.cos(phi_c), np.sin(phi_c)

        active_rotors = [i for i in range(c.N) if omega[i] >= 1.0]
        for i in range(c.N):
            if omega[i] < 1.0:
                for h in self.wake_funnels[i]:
                    h.visible = False
        if not active_rotors:
            return

        n_line = len(z_samples)
        pts_line_all = np.vstack([
            np.column_stack([
                c.HUB_X[i] - z_samples * tan_chi[i] * c.R * wf["ex_x"][i],
                c.HUB_Y[i] - z_samples * tan_chi[i] * c.R * wf["ex_y"][i],
                c.HUB_POS[i, 2] + z_samples * c.R,
            ])
            for i in active_rotors
        ])
        vel_line_all = inflow.offdisk_velocity(
            c, lam, body_vel, x[9:12], omega, pts_line_all, wf=wf, return_per_rotor=True
        )

        z_cuts, pts_rings_list = {}, []
        for idx_r, i in enumerate(active_rotors):
            vel_line = vel_line_all[i, idx_r * n_line:(idx_r + 1) * n_line, 2]
            below = np.flatnonzero(vel_line < v_thresh)
            if len(below) == 0:
                z_cut = c.WAKE_MAX_DIST_R
            elif below[0] == 0:
                z_cut = 0.25
            else:
                k0 = below[0] - 1
                v0_l, v1_l = vel_line[k0], vel_line[k0 + 1]
                frac = (v0_l - v_thresh) / max(v0_l - v1_l, 1e-6)
                z_cut = float(z_samples[k0] + frac * (z_samples[k0 + 1] - z_samples[k0]))
            z_rings = np.linspace(0.0, z_cut, WAKE_RINGS + 1)
            z_cuts[i] = z_rings
            pts_rings_list.append(np.column_stack([
                c.HUB_X[i] - z_rings * tan_chi[i] * c.R * wf["ex_x"][i],
                c.HUB_Y[i] - z_rings * tan_chi[i] * c.R * wf["ex_y"][i],
                c.HUB_POS[i, 2] + z_rings * c.R,
            ]))

        n_ring = WAKE_RINGS + 1
        vel_rings_all = inflow.offdisk_velocity(
            c, lam, body_vel, x[9:12], omega, np.vstack(pts_rings_list), wf=wf, return_per_rotor=True
        )

        for idx_r, i in enumerate(active_rotors):
            z_top = -c.HUB_POS[i, 2] - 0.001
            tan_c = tan_chi[i]
            ex_x, ex_y = wf["ex_x"][i], wf["ex_y"][i]
            er_x, er_y, sp = wf["er_x"][i], wf["er_y"][i], wf["spin"][i]
            z_rings = z_cuts[i]
            r_rings = c.R / np.sqrt(1.0 + z_rings / np.sqrt(z_rings ** 2 + 1.0))
            v_rings = np.maximum(vel_rings_all[i, idx_r * n_ring:(idx_r + 1) * n_ring, 2], 0.0)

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

    def draw_frame(self, part, frame_dt, rate, fps, snap=None, update_wake=True):
        """60 Hz atomic update: aircraft, blades, target cube, wind arrow, wake, bars, and timers."""
        if snap is None:
            snap = self._snapshot()
            if snap is None:
                return
        x = blend(snap["prev_x"], snap["x"], part)
        cmd_i = snap["prev_cmd"] + part * (snap["cmd"] - snap["prev_cmd"])
        rpm_i = snap["prev_rpm"] + part * (snap["rpm"] - snap["prev_rpm"])
        thr_i = snap["prev_thr"] + part * (snap["thr"] - snap["prev_thr"])
        wind_i = snap["prev_wind"] + part * (snap["wind"] - snap["prev_wind"])
        t_now = (snap["k"] - 1 + part) * self.c.DT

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
                self.wind_arrows.points = np.array([[tail, tail + 0.3 * w_view]], dtype=np.float32)
                self.wind_arrows.visible = True
            else:
                self.wind_arrows.visible = False

            if update_wake or (bool(self.show_wake.value) != self._wake_was_on):
                self._update_wake(x, snap=snap)
            self.draw_text(x, snap, rpm_i, thr_i, rate, fps, rate * self.c.DT, t_now)
        self.server.flush()

    def draw_text(self, x, snap, rpm_i, thr_i, rate, fps, rtf, t_now):
        name = self._mode_key()
        t_armed = snap["armed_ticks"] * self.c.DT
        state_lbl = "AUTOLAND" if snap["autoland"] else ("ARMED" if snap["armed"] else "DISARMED")
        if snap["cutoff"]:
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
            done = (snap["k"] >= m["ticks"]) or (m["kind"] == "autoland_endurance" and snap["cutoff"])
            if m["kind"] == "autoland_endurance":
                res_tag = f" ({snap['live_mission_result']})" if snap["live_mission_result"] else ""
                mission_tag = (f"<span style='color:#22a06b'>COMPLETE{res_tag}</span>" if done
                               else "RUNNING (until cutoff)")
                progress_html = ""
                time_info = f"Sim time: {t_now:.1f} s &nbsp;|&nbsp; {mission_tag}"
            else:
                pct = min(100.0, 100.0 * snap["k"] / max(1, m["ticks"]))
                res_tag = f" ({snap['live_mission_result']})" if snap["live_mission_result"] else ""
                mission_tag = (f"<span style='color:#22a06b'>COMPLETE{res_tag}</span>" if done
                               else "RUNNING")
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
            f"Bat: {snap['v_batt']:4.1f} V &nbsp;{snap['i_batt']:5.1f} A &nbsp;({100 * snap['soc']:.0f}% SOC)<br>"
            f"Limits: XY {snap['xy_lim']:.1f} | Z {snap['z_lim']:.1f} m/s | Yaw {snap['yaw_lim']:.0f} deg/s<br>"
            f"<span style='color:#888'>Sim: {rate:.0f} Hz (x{rtf:.2f} RT) · {fps:.0f} fps</span>"
            f"</div>"
        )
        self.rpm_bars.content = bars("rpm", rpm_i, 10000, "{:.0f}")
        self.thr_bars.content = bars("throttle", thr_i, 1.0, "{:.2f}")

    def draw_plots(self, snap=None):
        """10 Hz update for flight trail and Euler time-series uplot."""
        if snap is None:
            snap = self._snapshot()
            if snap is None:
                return
        x = snap["x"]
        p = to_view(x[:3])
        self.trail.append(p)
        if len(self.trail) > 1:
            pts = np.array(self.trail)
            self.trail_handle.points = np.stack([pts[:-1], pts[1:]], axis=1).astype(np.float32)
            self.trail_handle.visible = True
        roll_d, pitch_d = np.degrees(x[3:5])
        yaw_d = (np.degrees(x[5]) + 180.0) % 360.0 - 180.0
        self.plot_data.append((snap["k"] * self.c.DT, roll_d, pitch_d, yaw_d))
        if len(self.plot_data) > 1:
            self.euler_plot.data = tuple(np.array(col) for col in zip(*self.plot_data))

    def _physics_loop(self):
        """Dedicated 100 Hz simulation thread decoupled from 60 Hz browser rendering."""
        dt = self.c.DT
        next_time = stat_time = time.perf_counter()
        steps = 0
        while not self._stop_physics.is_set():
            now = time.perf_counter()
            stick, events = self.inputs.read()
            with self._state_lock:
                for e in events:
                    if e == "arm":
                        if self._mode_key() == "manual":
                            self.armed = not self.armed
                    elif e == "reset":
                        self.reset()

                next_time = max(next_time, now - 0.05)
                while next_time <= now:
                    if not self.paused:
                        self.tick(stick)
                        steps += 1
                    next_time += dt
                self._last_tick_time = next_time - dt

                if now - stat_time >= 1.0:
                    self._sim_rate = steps / (now - stat_time)
                    steps = 0
                    stat_time = now

            time.sleep(max(0.0, min(0.002, next_time - time.perf_counter())))

    # ---- Real-time loop ---------------------------------------------------
    def run(self):
        c = self.c
        self._stop_physics = threading.Event()
        phys_thread = threading.Thread(target=self._physics_loop, daemon=True)
        phys_thread.start()

        last_draw = stat_time = next_frame = next_plot = time.perf_counter()
        frames = 0
        fps = 0.0
        try:
            while True:
                now = time.perf_counter()
                if self._pending_apply is not None:
                    action_kind, c_new, g_path, g_data, note = self._pending_apply
                    self._pending_apply = None
                    with self._state_lock:
                        if c_new is not None:
                            self.c = c_new
                            self._config_mtimes = self._read_config_mtimes()
                            if not self.armed:
                                self.c_run = copy.copy(self.c)
                                self.c_run.ESC_SCALE = np.array(self.c.ESC_SCALE, dtype=float).copy()
                        self.gains_path = g_path
                        self.gains = g_data
                        new_ctrl = Controller(self.c_run, gains_at(self.gains, self.alpha.value))
                        self.ctrl.c = new_ctrl.c
                        self.ctrl.g = new_ctrl.g
                    self._refresh_sha_banner()
                    self._apply_mission_statuses({})
                    ts = datetime.now().strftime("%H:%M:%S")
                    if action_kind == "make":
                        banner_title = f"CONFIRMED: Controller made & loaded ({ts})"
                        toast_title = "Controller made & loaded"
                    else:
                        banner_title = f"CONFIRMED: Controller loaded ({ts})"
                        toast_title = "Controller loaded"
                    self.controller_confirm_html.content = _controller_confirm_html(
                        self.gains_path, self.gains, status=banner_title,
                    )
                    ctrl_sha = str(self.gains.get("hash", "missing"))
                    for client in self.server.get_clients().values():
                        client.add_notification(
                            toast_title,
                            f"Now using {self.gains_path.name} (hash {ctrl_sha}) in the simulator.",
                            color="green",
                            auto_close_seconds=8.0,
                        )
                    self._opt_progress = ("done", 1.0, note)
                    self._opt_dirty = True
                if self._pending_missions is not None:
                    statuses, note = self._pending_missions
                    self._pending_missions = None
                    self._apply_mission_statuses(statuses)
                    self.mission_plot_html.content = note
                    self.gen_missions_button.disabled = False
                if self._mission_progress_dirty:
                    self._mission_progress_dirty = False
                    self.mission_plot_html.content = self._mission_progress_txt
                    if not self._plotting_missions:
                        self.gen_missions_button.disabled = False
                if self._opt_dirty:
                    self._opt_dirty = False
                    self.opt_progress_html.content = _opt_progress_html(*self._opt_progress)

                snap = self._snapshot()
                if now >= next_frame:
                    next_frame = max(next_frame + 1 / FPS, now - 1 / FPS)
                    elapsed, last_draw = now - last_draw, now
                    if snap is not None:
                        part = 1.0 if self.paused else float(np.clip((now - snap["last_tick_time"]) / c.DT, 0.0, 1.0))
                        wake_due = now >= self._next_wake_draw
                        if wake_due:
                            self._next_wake_draw = now + 1 / WAKE_HZ
                        self.draw_frame(part, 0.0 if self.paused else elapsed, snap["sim_rate"], fps,
                                        snap=snap, update_wake=wake_due)
                        frames += 1

                if snap is not None and now >= next_plot:
                    next_plot = now + 1 / PLOT_HZ
                    self.draw_plots(snap=snap)

                if now - stat_time >= 1.0:
                    fps = frames / (now - stat_time)
                    frames = 0
                    stat_time = now
                    self._check_config_reload()

                time.sleep(max(0.0, min(0.002, next_frame - time.perf_counter())))
        finally:
            self._stop_physics.set()
            phys_thread.join(timeout=1.0)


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
