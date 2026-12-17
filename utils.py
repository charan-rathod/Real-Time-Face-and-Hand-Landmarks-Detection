"""Utility helpers for FPS calculation, coordinate mapping, and hand gesture rules."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

FINGER_NAMES: tuple[str, ...] = ("Thumb", "Index", "Middle", "Ring", "Pinky")
FINGERTIP_IDS: tuple[int, ...] = (4, 8, 12, 16, 20)
FINGER_PIP_IDS: tuple[int, ...] = (3, 6, 10, 14, 18)
FINGER_MCP_IDS: tuple[int, ...] = (2, 5, 9, 13, 17)


@dataclass(frozen=True)
class LandmarkPoint:
    """Simple landmark representation compatible with MediaPipe landmark objects."""

    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


def calculate_fps(
    prev_time: float,
    current_time: float,
    previous_fps: float = 0.0,
    smoothing: float = 0.0,
) -> float:
    """Compute frames per second safely without division-by-zero errors.

    Args:
        prev_time: Timestamp (seconds) of the previous frame.
        current_time: Timestamp (seconds) of the current frame.
        previous_fps: Prior smoothed FPS estimate used when smoothing > 0.
        smoothing: Exponential smoothing factor in [0.0, 0.99].

    Returns:
        Non-negative FPS value. Returns previous_fps (or 0.0) when delta <= 0.
    """
    delta = current_time - prev_time
    if delta <= 0.0:
        return max(0.0, float(previous_fps))

    instant_fps = 1.0 / delta
    alpha = min(max(float(smoothing), 0.0), 0.99)
    if alpha > 0.0 and previous_fps > 0.0:
        return alpha * previous_fps + (1.0 - alpha) * instant_fps
    return instant_fps


class FPSTracker:
    """Tracks smoothed real-time FPS using a monotonic high-resolution clock."""

    def __init__(self, smoothing: float = 0.85) -> None:
        self.smoothing = min(max(float(smoothing), 0.0), 0.99)
        self._last_time: float | None = None
        self._fps: float = 0.0

    @property
    def fps(self) -> float:
        return self._fps

    def update(self, current_time: float | None = None) -> float:
        now = time.perf_counter() if current_time is None else float(current_time)
        if self._last_time is None:
            self._last_time = now
            return self._fps

        self._fps = calculate_fps(
            self._last_time,
            now,
            previous_fps=self._fps,
            smoothing=self.smoothing,
        )
        self._last_time = now
        return self._fps


def normalized_to_pixel(
    norm_x: float,
    norm_y: float,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int]:
    """Convert MediaPipe normalized [0, 1] coordinates into clamped pixel coordinates."""
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame_width and frame_height must be positive integers.")

    clamped_x = min(max(float(norm_x), 0.0), 1.0)
    clamped_y = min(max(float(norm_y), 0.0), 1.0)
    px = min(int(clamped_x * frame_width), frame_width - 1)
    py = min(int(clamped_y * frame_height), frame_height - 1)
    return px, py


def _distance_2d(a: Any, b: Any) -> float:
    return math.hypot(float(a.x) - float(b.x), float(a.y) - float(b.y))


def extract_landmarks(
    landmark_list: Any,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> list[dict[str, float | int]]:
    """Extract normalized (x, y, z) and optional pixel coordinates from landmarks."""
    if landmark_list is None:
        return []

    raw_items = getattr(landmark_list, "landmark", landmark_list)
    if raw_items is None:
        return []

    include_pixels = (
        frame_width is not None
        and frame_height is not None
        and frame_width > 0
        and frame_height > 0
    )

    extracted: list[dict[str, float | int]] = []
    for idx, lm in enumerate(raw_items):
        entry: dict[str, float | int] = {
            "index": idx,
            "x": float(lm.x),
            "y": float(lm.y),
            "z": float(getattr(lm, "z", 0.0)),
        }
        if include_pixels:
            px, py = normalized_to_pixel(lm.x, lm.y, frame_width, frame_height)  # type: ignore[arg-type]
            entry["px"] = px
            entry["py"] = py
        extracted.append(entry)
    return extracted


def extract_fingertips(
    landmark_list: Any,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> dict[str, dict[str, float | int]]:
    """Extract coordinates for the five fingertip landmarks (indices 4, 8, 12, 16, 20)."""
    landmarks = extract_landmarks(landmark_list, frame_width, frame_height)
    if len(landmarks) < 21:
        return {}

    return {
        name: landmarks[tip_id]
        for name, tip_id in zip(FINGER_NAMES, FINGERTIP_IDS)
    }


def _get_landmark_sequence(landmark_list: Any) -> Sequence[Any]:
    if landmark_list is None:
        return ()
    raw_items = getattr(landmark_list, "landmark", landmark_list)
    return list(raw_items) if raw_items is not None else ()


def _is_thumb_open(landmarks: Sequence[Any], handedness: str = "Right") -> bool:
    """Determine if the thumb is extended using palm-relative geometry."""
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    index_mcp = landmarks[5]
    pinky_mcp = landmarks[17]

    # Distance from pinky base separates an extended thumb from a tucked thumb
    # cleanly for both left/right hands and rotated poses like Thumbs Up.
    tip_to_pinky = _distance_2d(thumb_tip, pinky_mcp)
    ip_to_pinky = _distance_2d(thumb_ip, pinky_mcp)
    if tip_to_pinky > ip_to_pinky * 1.12:
        return True

    # Fallback horizontal check when palm is upright and facing the camera.
    hand = handedness.strip().lower()
    palm_facing_right_thumb = float(index_mcp.x) > float(pinky_mcp.x)
    if hand == "left" or palm_facing_right_thumb:
        return float(thumb_tip.x) > float(thumb_ip.x) + 0.02
    return float(thumb_tip.x) < float(thumb_ip.x) - 0.02


def count_fingers(
    landmark_list: Any,
    handedness: str = "Right",
) -> tuple[int, dict[str, bool]]:
    """Count open fingers from 21 hand landmarks using geometric tip-vs-joint checks.

    Returns:
        (open_count, finger_states) where finger_states maps finger names to booleans.
    """
    landmarks = _get_landmark_sequence(landmark_list)
    if len(landmarks) < 21:
        return 0, {name: False for name in FINGER_NAMES}

    wrist = landmarks[0]
    states: dict[str, bool] = {"Thumb": _is_thumb_open(landmarks, handedness=handedness)}

    # Index, Middle, Ring, Pinky: extended when tip is above PIP (smaller y)
    # and farther from the wrist than the PIP joint.
    for name, tip_id, pip_id in zip(FINGER_NAMES[1:], FINGERTIP_IDS[1:], FINGER_PIP_IDS[1:]):
        tip = landmarks[tip_id]
        pip = landmarks[pip_id]
        is_above_pip = float(tip.y) < float(pip.y) - 0.015
        is_farther_from_wrist = _distance_2d(tip, wrist) > _distance_2d(pip, wrist) * 1.02
        states[name] = is_above_pip and is_farther_from_wrist

    open_count = sum(1 for is_open in states.values() if is_open)
    return open_count, states


def classify_gesture(landmark_list: Any, handedness: str = "Right") -> str:
    """Classify basic static hand gestures from 21 landmarks using geometric rules.

    Recognized gestures:
        - Open Palm: all 5 fingers open
        - Closed Fist: 0 fingers open
        - Peace Sign: index and middle open, ring and pinky closed
        - Thumbs Up: only thumb open and pointing upward relative to its base/wrist
    """
    landmarks = _get_landmark_sequence(landmark_list)
    if len(landmarks) < 21:
        return "None"

    open_count, states = count_fingers(landmarks, handedness=handedness)

    if all(states.values()):
        return "Open Palm"

    if open_count == 0:
        return "Closed Fist"

    if (
        states["Index"]
        and states["Middle"]
        and not states["Ring"]
        and not states["Pinky"]
    ):
        return "Peace Sign"

    if (
        states["Thumb"]
        and not states["Index"]
        and not states["Middle"]
        and not states["Ring"]
        and not states["Pinky"]
    ):
        thumb_tip = landmarks[4]
        thumb_mcp = landmarks[2]
        wrist = landmarks[0]
        if float(thumb_tip.y) < float(thumb_mcp.y) - 0.04 and float(thumb_tip.y) < float(wrist.y) - 0.04:
            return "Thumbs Up"

    return f"{open_count} Finger{'s' if open_count != 1 else ''}"


def build_screenshot_path(output_dir: str | Path, prefix: str = "capture") -> Path:
    """Create a Windows-safe timestamped PNG path inside output_dir."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return directory / f"{prefix}_{timestamp}.png"
