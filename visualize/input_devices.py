"""Held-key and joystick input read by Python itself (Viser does not report these).
Returns commands in -1..1: forward, right, up, yaw, plus button presses."""
import os
import sys

# (axis index, sign) for an Xbox-style pad. Edit these if your stick behaves differently.
if sys.platform.startswith("win"):
    AXES = {"yaw": (0, 1), "up": (1, -1), "right": (2, 1), "forward": (3, -1)}
else:
    AXES = {"yaw": (0, 1), "up": (1, -1), "right": (3, 1), "forward": (4, -1)}
DEADBAND = 0.08


class Inputs:
    def __init__(self):
        self.held, self.events, self.pad, self.status = set(), [], None, []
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
        except Exception as e:                       # no display, or permission missing
            self.status.append(f"keyboard unavailable ({type(e).__name__})")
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
        k = self.held
        out = {"forward": ("w" in k) - ("s" in k), "right": ("d" in k) - ("a" in k),
               "up": ("up" in k) - ("down" in k), "yaw": ("right" in k) - ("left" in k)}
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
