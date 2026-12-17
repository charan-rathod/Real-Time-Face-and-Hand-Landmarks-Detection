"""Virtual mouse controller using hand landmarks (cursor move, clicks, and scrolling)."""

from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from config import MouseConfig
from utils import _distance_2d, _get_landmark_sequence, count_fingers

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800


class MouseBackend(Protocol):
    """Abstract OS mouse backend so unit tests can run without moving the real cursor."""

    def screen_size(self) -> tuple[int, int]: ...
    def move_to(self, x: int, y: int) -> None: ...
    def left_click(self) -> None: ...
    def right_click(self) -> None: ...
    def scroll(self, delta: int) -> None: ...


class Win32MouseBackend:
    """Native Windows user32.dll mouse backend (no external packages needed)."""

    def __init__(self) -> None:
        if not sys.platform.startswith("win"):
            raise RuntimeError("Win32MouseBackend is only supported on Windows.")
        self._user32 = ctypes.windll.user32

    def screen_size(self) -> tuple[int, int]:
        return int(self._user32.GetSystemMetrics(0)), int(self._user32.GetSystemMetrics(1))

    def move_to(self, x: int, y: int) -> None:
        self._user32.SetCursorPos(int(x), int(y))

    def left_click(self) -> None:
        self._user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        self._user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def right_click(self) -> None:
        self._user32.mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
        self._user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)

    def scroll(self, delta: int) -> None:
        self._user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, int(delta), 0)


class NullMouseBackend:
    """No-op backend used in tests or non-Windows headless runs."""

    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self.width = width
        self.height = height
        self.moves: list[tuple[int, int]] = []
        self.left_clicks = 0
        self.right_clicks = 0
        self.scrolls: list[int] = []

    def screen_size(self) -> tuple[int, int]:
        return self.width, self.height

    def move_to(self, x: int, y: int) -> None:
        self.moves.append((x, y))

    def left_click(self) -> None:
        self.left_clicks += 1

    def right_click(self) -> None:
        self.right_clicks += 1

    def scroll(self, delta: int) -> None:
        self.scrolls.append(delta)


@dataclass
class MouseAction:
    """State emitted by VirtualMouseController for HUD rendering and analytics."""

    enabled: bool = False
    active: bool = False
    cursor_x: int = 0
    cursor_y: int = 0
    norm_x: float = 0.5
    norm_y: float = 0.5
    action: str = "Disabled"


class VirtualMouseController:
    """Maps hand gestures to smoothed cursor movement, clicks, and scrolling.

    Controls (when enabled):
        - Index finger only (or Index + Thumb open): Move cursor smoothly.
        - Thumb + Index pinch: Left click (with cooldown).
        - Thumb + Middle pinch: Right click (with cooldown).
        - Index + Middle open (Peace sign) moved vertically from anchor: Scroll Up / Down.
    """

    def __init__(
        self,
        config: MouseConfig | None = None,
        backend: MouseBackend | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.config = config or MouseConfig()
        if backend is not None:
            self._backend = backend
        elif sys.platform.startswith("win"):
            self._backend = Win32MouseBackend()
        else:
            self._backend = NullMouseBackend()

        self.enabled = self.config.enabled_by_default if enabled is None else enabled
        sw, sh = self._backend.screen_size()
        self._smooth_x = sw / 2.0
        self._smooth_y = sh / 2.0
        self._last_click_time = 0.0
        self._last_scroll_time = 0.0
        self._scroll_anchor_y: float | None = None

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        self._scroll_anchor_y = None
        return self.enabled

    def update(
        self,
        landmark_list: Any,
        handedness: str = "Right",
        frame_width: int = 800,
        frame_height: int = 600,
        current_time: float | None = None,
    ) -> MouseAction:
        """Process 21 hand landmarks and perform OS mouse action if enabled."""
        if not self.enabled:
            return MouseAction(
                enabled=False,
                active=False,
                cursor_x=int(self._smooth_x),
                cursor_y=int(self._smooth_y),
                action="Disabled (Press M)",
            )

        landmarks: Sequence[Any] = _get_landmark_sequence(landmark_list)
        if len(landmarks) < 21:
            self._scroll_anchor_y = None
            return MouseAction(
                enabled=True,
                active=False,
                cursor_x=int(self._smooth_x),
                cursor_y=int(self._smooth_y),
                action="Waiting for Hand",
            )

        now = time.perf_counter() if current_time is None else float(current_time)
        aspect = float(frame_width) / float(frame_height) if frame_height > 0 else 1.0
        _, states = count_fingers(landmarks, handedness=handedness, aspect=aspect)

        index_tip = landmarks[8]
        thumb_tip = landmarks[4]
        middle_tip = landmarks[12]
        wrist = landmarks[0]
        middle_mcp = landmarks[9]

        palm_scale = max(_distance_2d(wrist, middle_mcp, aspect), 1e-6)
        left_pinch_ratio = _distance_2d(thumb_tip, index_tip, aspect) / palm_scale
        right_pinch_ratio = _distance_2d(thumb_tip, middle_tip, aspect) / palm_scale

        # Map active sub-frame [margin, 1 - margin] -> [0, 1] for full screen reach.
        m = min(max(self.config.frame_margin, 0.0), 0.4)
        span = max(1.0 - 2.0 * m, 1e-6)
        mapped_x = min(max((float(index_tip.x) - m) / span, 0.0), 1.0)
        mapped_y = min(max((float(index_tip.y) - m) / span, 0.0), 1.0)

        sw, sh = self._backend.screen_size()
        target_x = mapped_x * max(sw - 1, 1)
        target_y = mapped_y * max(sh - 1, 1)

        alpha = min(max(self.config.smoothing, 0.05), 1.0)
        self._smooth_x = self._smooth_x + (target_x - self._smooth_x) * alpha
        self._smooth_y = self._smooth_y + (target_y - self._smooth_y) * alpha
        cx, cy = int(round(self._smooth_x)), int(round(self._smooth_y))

        action = "Hover"

        # 1. Scroll gesture: Peace Sign (Index + Middle open, Ring + Pinky closed)
        if states["Index"] and states["Middle"] and not states["Ring"] and not states["Pinky"]:
            if self._scroll_anchor_y is None:
                self._scroll_anchor_y = float(index_tip.y)
                action = "Scroll Ready"
            else:
                dy = float(index_tip.y) - self._scroll_anchor_y
                if abs(dy) > self.config.scroll_deadzone_y and (now - self._last_scroll_time) >= self.config.scroll_cooldown_seconds:
                    step = self.config.scroll_step if dy < 0 else -self.config.scroll_step
                    self._backend.scroll(step)
                    self._last_scroll_time = now
                    action = "Scroll Up" if dy < 0 else "Scroll Down"
                else:
                    action = "Scroll Mode"
            return MouseAction(
                enabled=True,
                active=True,
                cursor_x=cx,
                cursor_y=cy,
                norm_x=mapped_x,
                norm_y=mapped_y,
                action=action,
            )

        self._scroll_anchor_y = None

        # 2. Move cursor when Index is raised
        if states["Index"] and not states["Ring"] and not states["Pinky"]:
            self._backend.move_to(cx, cy)
            action = "Move"

        # 3. Left Click: Thumb + Index pinch (only when Index is raised above its MCP knuckle)
        index_active = float(index_tip.y) < float(landmarks[5].y)
        middle_active = float(middle_tip.y) < float(landmarks[9].y)

        if (
            index_active
            and left_pinch_ratio < self.config.pinch_threshold
            and (now - self._last_click_time) >= self.config.click_cooldown_seconds
        ):
            self._backend.left_click()
            self._last_click_time = now
            action = "Left Click"
        # 4. Right Click: Thumb + Middle pinch (only when Middle is raised above its MCP knuckle)
        elif (
            middle_active
            and right_pinch_ratio < self.config.pinch_threshold
            and (now - self._last_click_time) >= self.config.click_cooldown_seconds
        ):
            self._backend.right_click()
            self._last_click_time = now
            action = "Right Click"

        return MouseAction(
            enabled=True,
            active=True,
            cursor_x=cx,
            cursor_y=cy,
            norm_x=mapped_x,
            norm_y=mapped_y,
            action=action,
        )
