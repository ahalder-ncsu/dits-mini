"""Held-key and gamepad input capture (Viser does not report held flight keys).

Returns normalized commands in [-1, 1] for forward, right, up, yaw, plus arm/reset events.
"""
import os
import sys

# Axis mapping (axis_index, sign) for an Xbox-style controller
if sys.platform.startswith("win"):
    AXES = {"yaw": (0, 1), "up": (1, -1), "right": (2, 1), "forward": (3, -1)}
else:
    AXES = {"yaw": (0, 1), "up": (1, -1), "right": (3, 1), "forward": (4, -1)}
DEADBAND = 0.08


# ---------------------------------------------------------------------------
# Task 1: Non-Blocking Keyboard & Gamepad Input Reader
# ---------------------------------------------------------------------------
class Inputs:
    """Listens to OS keyboard events (pynput) and optional USB gamepad (pygame)."""

    def __init__(self):
        self.held, self.events, self.pad, self.status = set(), [], None, []
        self._init_keyboard()
        self._init_joystick()

    def _init_keyboard(self):
        try:
            from pynput import keyboard

            def name(key):
                return (getattr(key, "char", None) or getattr(key, "name", "")).lower()

            def press(key):
                k = name(key)
                if k in ("space", "r") and k not in self.held:
                    self.events.append("arm" if k == "space" else "reset")
                self.held.add(k)

            keyboard.Listener(on_press=press, on_release=lambda k: self.held.discard(name(k))).start()
            self.status.append("keyboard ready")
        except Exception as e:                       # No display or OS input permissions missing
            self.status.append(f"keyboard unavailable ({type(e).__name__})")

    def _init_joystick(self):
        try:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame
            self.pygame = pygame
            pygame.display.init()
            pygame.joystick.init()
            if pygame.joystick.get_count():
                self.pad = pygame.joystick.Joystick(0)
                self.status.append(f"joystick: {self.pad.get_name()}")
            else:
                self.status.append("no joystick")
        except Exception as e:
            self.status.append(f"joystick unavailable ({type(e).__name__})")

    def read(self):
        """Return (stick_dict, events_list) for the current simulator tick."""
        k = self.held
        out = {
            "forward": ("w" in k) - ("s" in k),
            "right": ("d" in k) - ("a" in k),
            "up": ("up" in k) - ("down" in k),
            "yaw": ("right" in k) - ("left" in k),
        }
        if self.pad is not None:
            for event in self.pygame.event.get():
                if event.type == self.pygame.JOYBUTTONDOWN and event.button in (0, 1):
                    self.events.append("arm" if event.button == 0 else "reset")
            for key, (axis, sign) in AXES.items():
                if axis < self.pad.get_numaxes():
                    v = sign * self.pad.get_axis(axis)
                    if abs(v) > DEADBAND:
                        out[key] = v
        events, self.events = self.events, []
        return out, events
