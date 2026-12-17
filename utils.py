"""Utility helpers for FPS, coordinates, hand gestures, facial structure, eyes, blinks, and emotions."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

FINGER_NAMES: tuple[str, ...] = ("Thumb", "Index", "Middle", "Ring", "Pinky")
FINGERTIP_IDS: tuple[int, ...] = (4, 8, 12, 16, 20)
FINGER_PIP_IDS: tuple[int, ...] = (3, 6, 10, 14, 18)
FINGER_MCP_IDS: tuple[int, ...] = (2, 5, 9, 13, 17)

# MediaPipe FaceMesh 6-point Eye Aspect Ratio (EAR) indices
LEFT_EYE_EAR_IDS: tuple[int, int, int, int, int, int] = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_IDS: tuple[int, int, int, int, int, int] = (362, 385, 387, 263, 373, 380)

# MediaPipe Iris center landmark indices (available when refine_face_landmarks=True -> 478 pts)
LEFT_IRIS_CENTER_ID = 468
RIGHT_IRIS_CENTER_ID = 473


@dataclass(frozen=True)
class LandmarkPoint:
    """Simple landmark representation compatible with MediaPipe landmark objects."""

    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


@dataclass
class HandAnalysis:
    """Detailed analysis describing what a detected hand is doing."""

    detected: bool = False
    finger_count: int = 0
    finger_states: dict[str, bool] = field(
        default_factory=lambda: {name: False for name in FINGER_NAMES}
    )
    open_fingers: list[str] = field(default_factory=list)
    gesture: str = "None"
    pinch_ratio: float = 1.0
    is_pinching: bool = False
    hand_state: str = "Not detected"


@dataclass
class FaceAnalysis:
    """Face structure ratios, eye/blink metrics, gaze direction, and heuristic emotion."""

    detected: bool = False
    face_width: float = 0.0
    face_height: float = 0.0
    face_aspect_ratio: float = 0.0
    jaw_to_cheek_ratio: float = 0.0
    eye_to_face_ratio: float = 0.0
    mouth_to_face_ratio: float = 0.0
    face_shape: str = "Unknown"

    left_ear: float = 0.0
    right_ear: float = 0.0
    avg_ear: float = 0.0
    left_eye_open: bool = False
    right_eye_open: bool = False
    is_blinking: bool = False
    blink_count: int = 0
    blink_rate_per_min: float = 0.0

    gaze_direction: str = "Unknown"
    mouth_aspect_ratio: float = 0.0
    smile_score: float = 0.0
    brow_height_ratio: float = 0.0
    emotion: str = "Unknown"
    serious_look: bool = False


def calculate_fps(
    prev_time: float,
    current_time: float,
    previous_fps: float = 0.0,
    smoothing: float = 0.0,
) -> float:
    """Compute frames per second safely without division-by-zero errors."""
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


class BlinkTracker:
    """Detects blinks from Eye Aspect Ratio (EAR) and computes blinks per minute."""

    def __init__(
        self,
        ear_threshold: float = 0.21,
        min_closed_frames: int = 1,
        window_seconds: float = 60.0,
    ) -> None:
        self.ear_threshold = float(ear_threshold)
        self.min_closed_frames = max(1, int(min_closed_frames))
        self.window_seconds = max(1.0, float(window_seconds))
        self._closed_frames = 0
        self._blink_count = 0
        self._blink_timestamps: deque[float] = deque()
        self._start_time: float | None = None

    @property
    def blink_count(self) -> int:
        return self._blink_count

    def update(
        self,
        avg_ear: float,
        face_detected: bool = True,
        current_time: float | None = None,
    ) -> tuple[bool, int, float]:
        """Update blink state and return (is_blinking_now, total_blinks, blinks_per_min)."""
        now = time.perf_counter() if current_time is None else float(current_time)
        if self._start_time is None:
            self._start_time = now

        if not face_detected or avg_ear <= 0.0:
            self._closed_frames = 0
            rate = self._compute_rate(now)
            return False, self._blink_count, rate

        is_closed = avg_ear < self.ear_threshold
        if is_closed:
            self._closed_frames += 1
        else:
            if self._closed_frames >= self.min_closed_frames:
                self._blink_count += 1
                self._blink_timestamps.append(now)
            self._closed_frames = 0

        rate = self._compute_rate(now)
        return is_closed, self._blink_count, rate

    def _compute_rate(self, now: float) -> float:
        cutoff = now - self.window_seconds
        while self._blink_timestamps and self._blink_timestamps[0] < cutoff:
            self._blink_timestamps.popleft()

        if self._start_time is None or not self._blink_timestamps:
            return 0.0

        elapsed = min(max(now - self._start_time, 0.0), self.window_seconds)
        if elapsed < 2.0:
            return 0.0
        return len(self._blink_timestamps) * (60.0 / elapsed)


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


def _distance_2d(a: Any, b: Any, aspect: float = 1.0) -> float:
    return math.hypot((float(a.x) - float(b.x)) * aspect, float(a.y) - float(b.y))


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


def _is_thumb_open(
    landmarks: Sequence[Any],
    handedness: str = "Right",
    aspect: float = 1.0,
) -> bool:
    """Determine if the thumb is extended using palm-relative geometry."""
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    index_mcp = landmarks[5]
    pinky_mcp = landmarks[17]

    tip_to_pinky = _distance_2d(thumb_tip, pinky_mcp, aspect)
    ip_to_pinky = _distance_2d(thumb_ip, pinky_mcp, aspect)
    if tip_to_pinky > ip_to_pinky * 1.12:
        return True

    hand = handedness.strip().lower()
    palm_facing_right_thumb = float(index_mcp.x) > float(pinky_mcp.x)
    if hand == "left" or palm_facing_right_thumb:
        return float(thumb_tip.x) > float(thumb_ip.x) + 0.02
    return float(thumb_tip.x) < float(thumb_ip.x) - 0.02


def count_fingers(
    landmark_list: Any,
    handedness: str = "Right",
    aspect: float = 1.0,
) -> tuple[int, dict[str, bool]]:
    """Count open fingers from 21 hand landmarks using geometric tip-vs-joint checks."""
    landmarks = _get_landmark_sequence(landmark_list)
    if len(landmarks) < 21:
        return 0, {name: False for name in FINGER_NAMES}

    wrist = landmarks[0]
    states: dict[str, bool] = {
        "Thumb": _is_thumb_open(landmarks, handedness=handedness, aspect=aspect)
    }

    for name, tip_id, pip_id in zip(FINGER_NAMES[1:], FINGERTIP_IDS[1:], FINGER_PIP_IDS[1:]):
        tip = landmarks[tip_id]
        pip = landmarks[pip_id]
        is_above_pip = float(tip.y) < float(pip.y) - 0.015
        is_farther_from_wrist = (
            _distance_2d(tip, wrist, aspect) > _distance_2d(pip, wrist, aspect) * 1.02
        )
        states[name] = is_above_pip and is_farther_from_wrist

    open_count = sum(1 for is_open in states.values() if is_open)
    return open_count, states


def classify_gesture(
    landmark_list: Any,
    handedness: str = "Right",
    aspect: float = 1.0,
) -> str:
    """Classify basic static hand gestures from 21 landmarks using geometric rules."""
    landmarks = _get_landmark_sequence(landmark_list)
    if len(landmarks) < 21:
        return "None"

    open_count, states = count_fingers(landmarks, handedness=handedness, aspect=aspect)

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


def analyze_hand(
    landmark_list: Any,
    handedness: str = "Right",
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> HandAnalysis:
    """Return a rich summary of finger states, pinch/hold ratio, and hand state."""
    landmarks = _get_landmark_sequence(landmark_list)
    if len(landmarks) < 21:
        return HandAnalysis()

    aspect = (
        float(frame_width) / float(frame_height)
        if frame_width and frame_height and frame_height > 0
        else 1.0
    )
    count, states = count_fingers(landmarks, handedness=handedness, aspect=aspect)
    open_fingers = [name for name, is_open in states.items() if is_open]
    gesture = classify_gesture(landmarks, handedness=handedness, aspect=aspect)

    palm_scale = max(_distance_2d(landmarks[0], landmarks[9], aspect), 1e-6)
    pinch_dist = _distance_2d(landmarks[4], landmarks[8], aspect)
    pinch_ratio = pinch_dist / palm_scale
    is_pinching = pinch_ratio < 0.35 and count > 0

    if is_pinching and gesture not in ("Open Palm", "Closed Fist", "Thumbs Up"):
        hand_state = "Pinching / Holding (Thumb+Index)"
    elif gesture == "Open Palm":
        hand_state = "Open Palm (All 5 fingers)"
    elif gesture == "Closed Fist":
        hand_state = "Closed Fist (0 fingers)"
    elif open_fingers:
        hand_state = f"{gesture} ({', '.join(open_fingers)})"
    else:
        hand_state = gesture

    return HandAnalysis(
        detected=True,
        finger_count=count,
        finger_states=states,
        open_fingers=open_fingers,
        gesture=gesture,
        pinch_ratio=pinch_ratio,
        is_pinching=is_pinching,
        hand_state=hand_state,
    )


def compute_eye_aspect_ratio(
    landmarks: Sequence[Any],
    eye_indices: tuple[int, int, int, int, int, int],
    aspect: float = 1.0,
) -> float:
    """Compute the 6-point Eye Aspect Ratio (EAR) safely."""
    if len(landmarks) <= max(eye_indices):
        return 0.0
    p0, p1, p2, p3, p4, p5 = (landmarks[i] for i in eye_indices)
    vertical_1 = _distance_2d(p1, p5, aspect)
    vertical_2 = _distance_2d(p2, p4, aspect)
    horizontal = _distance_2d(p0, p3, aspect)
    if horizontal <= 1e-6:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def analyze_face_structure(
    landmarks: Sequence[Any],
    aspect: float = 1.0,
) -> dict[str, float | str]:
    """Compute face dimensions, aspect/proportion ratios, and coarse face shape."""
    if len(landmarks) < 468:
        return {
            "face_width": 0.0,
            "face_height": 0.0,
            "face_aspect_ratio": 0.0,
            "jaw_to_cheek_ratio": 0.0,
            "eye_to_face_ratio": 0.0,
            "mouth_to_face_ratio": 0.0,
            "face_shape": "Unknown",
        }

    face_height = _distance_2d(landmarks[10], landmarks[152], aspect)
    face_width = max(_distance_2d(landmarks[234], landmarks[454], aspect), 1e-6)
    jaw_width = _distance_2d(landmarks[172], landmarks[397], aspect)
    inter_ocular = _distance_2d(landmarks[33], landmarks[263], aspect)
    mouth_width = _distance_2d(landmarks[61], landmarks[291], aspect)

    aspect_ratio = face_height / face_width
    jaw_to_cheek = jaw_width / face_width
    eye_to_face = inter_ocular / face_width
    mouth_to_face = mouth_width / face_width

    if aspect_ratio >= 1.48:
        face_shape = "Oblong / Long"
    elif aspect_ratio <= 1.18:
        face_shape = "Round" if jaw_to_cheek < 0.84 else "Square"
    else:
        face_shape = "Square / Angular" if jaw_to_cheek >= 0.86 else "Oval"

    return {
        "face_width": face_width,
        "face_height": face_height,
        "face_aspect_ratio": aspect_ratio,
        "jaw_to_cheek_ratio": jaw_to_cheek,
        "eye_to_face_ratio": eye_to_face,
        "mouth_to_face_ratio": mouth_to_face,
        "face_shape": face_shape,
    }


def estimate_gaze_direction(
    landmarks: Sequence[Any],
    is_blinking: bool = False,
) -> str:
    """Estimate eye turning / gaze direction using refined iris landmarks (468, 473)."""
    if is_blinking:
        return "Blinking / Closed"
    if len(landmarks) < 478:
        return "Center"

    def eye_ratios(outer_id: int, inner_id: int, top_id: int, bottom_id: int, iris_id: int) -> tuple[float, float]:
        min_x = min(float(landmarks[outer_id].x), float(landmarks[inner_id].x))
        max_x = max(float(landmarks[outer_id].x), float(landmarks[inner_id].x))
        min_y = min(float(landmarks[top_id].y), float(landmarks[bottom_id].y))
        max_y = max(float(landmarks[top_id].y), float(landmarks[bottom_id].y))
        span_x = max(max_x - min_x, 1e-6)
        span_y = max(max_y - min_y, 1e-6)
        hx = (float(landmarks[iris_id].x) - min_x) / span_x
        vy = (float(landmarks[iris_id].y) - min_y) / span_y
        return hx, vy

    lhx, lvy = eye_ratios(33, 133, 159, 145, LEFT_IRIS_CENTER_ID)
    rhx, rvy = eye_ratios(263, 362, 386, 374, RIGHT_IRIS_CENTER_ID)
    avg_h = (lhx + rhx) / 2.0
    avg_v = (lvy + rvy) / 2.0

    if avg_h < 0.41:
        return "Looking Left"
    if avg_h > 0.59:
        return "Looking Right"
    if avg_v < 0.35:
        return "Looking Up"
    if avg_v > 0.65:
        return "Looking Down"
    return "Center"


def classify_emotion(
    landmarks: Sequence[Any],
    avg_ear: float | None = None,
    aspect: float = 1.0,
) -> tuple[str, dict[str, float | bool]]:
    """Classify facial expression (Laughing, Happy/Smiling, Sad, Surprised, Serious Look, Neutral)
    using geometric FaceMesh landmark ratios.

    Note: This is a lightweight geometric heuristic, not a trained affect model.
    """
    if len(landmarks) < 468:
        return "Unknown", {
            "mouth_aspect_ratio": 0.0,
            "smile_score": 0.0,
            "brow_height_ratio": 0.0,
            "serious_look": False,
        }

    inter_ocular = max(_distance_2d(landmarks[33], landmarks[263], aspect), 1e-6)
    mouth_width = max(_distance_2d(landmarks[61], landmarks[291], aspect), 1e-6)
    mouth_open = _distance_2d(landmarks[13], landmarks[14], aspect)

    mar = mouth_open / mouth_width
    mouth_width_ratio = mouth_width / inter_ocular

    mouth_center_y = (float(landmarks[13].y) + float(landmarks[14].y)) / 2.0
    corners_avg_y = (float(landmarks[61].y) + float(landmarks[291].y)) / 2.0
    smile_score = (mouth_center_y - corners_avg_y) / inter_ocular

    left_brow_dist = float(landmarks[159].y) - float(landmarks[105].y)
    right_brow_dist = float(landmarks[386].y) - float(landmarks[334].y)
    brow_height_ratio = ((left_brow_dist + right_brow_dist) / 2.0) / inter_ocular
    inner_brow_gap = _distance_2d(landmarks[107], landmarks[336], aspect) / inter_ocular

    if avg_ear is None:
        l_ear = compute_eye_aspect_ratio(landmarks, LEFT_EYE_EAR_IDS, aspect=aspect)
        r_ear = compute_eye_aspect_ratio(landmarks, RIGHT_EYE_EAR_IDS, aspect=aspect)
        avg_ear = (l_ear + r_ear) / 2.0

    serious_look = (
        (brow_height_ratio < 0.16 or inner_brow_gap < 0.22)
        and mar < 0.10
        and smile_score <= 0.012
    )

    if mar > 0.24 and (smile_score > 0.015 or mouth_width_ratio > 0.56):
        emotion = "Laughing"
    elif mar > 0.30 and brow_height_ratio > 0.24 and avg_ear > 0.24:
        emotion = "Surprised"
    elif smile_score > 0.022 or (mouth_width_ratio > 0.56 and smile_score > -0.01):
        emotion = "Happy / Smiling"
    elif smile_score < -0.038 and mar < 0.14:
        emotion = "Sad"
    elif serious_look:
        emotion = "Serious Look"
    else:
        emotion = "Neutral"

    return emotion, {
        "mouth_aspect_ratio": mar,
        "smile_score": smile_score,
        "brow_height_ratio": brow_height_ratio,
        "serious_look": serious_look or emotion == "Serious Look",
    }


def analyze_face(
    landmark_list: Any,
    ear_threshold: float = 0.21,
    blink_tracker: BlinkTracker | None = None,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> FaceAnalysis:
    """Run complete face structure, eye/blink, gaze, and emotion analysis."""
    landmarks = _get_landmark_sequence(landmark_list)
    if len(landmarks) < 468:
        if blink_tracker is not None:
            _, count, rate = blink_tracker.update(0.0, face_detected=False)
            return FaceAnalysis(detected=False, blink_count=count, blink_rate_per_min=rate)
        return FaceAnalysis(detected=False)

    aspect = (
        float(frame_width) / float(frame_height)
        if frame_width and frame_height and frame_height > 0
        else 1.0
    )
    structure = analyze_face_structure(landmarks, aspect=aspect)
    left_ear = compute_eye_aspect_ratio(landmarks, LEFT_EYE_EAR_IDS, aspect=aspect)
    right_ear = compute_eye_aspect_ratio(landmarks, RIGHT_EYE_EAR_IDS, aspect=aspect)
    avg_ear = (left_ear + right_ear) / 2.0

    if blink_tracker is not None:
        is_blinking, blink_count, blink_rate = blink_tracker.update(avg_ear, face_detected=True)
    else:
        is_blinking = avg_ear < ear_threshold
        blink_count = 0
        blink_rate = 0.0

    gaze = estimate_gaze_direction(landmarks, is_blinking=is_blinking)
    emotion, emo_metrics = classify_emotion(landmarks, avg_ear=avg_ear, aspect=aspect)

    return FaceAnalysis(
        detected=True,
        face_width=float(structure["face_width"]),
        face_height=float(structure["face_height"]),
        face_aspect_ratio=float(structure["face_aspect_ratio"]),
        jaw_to_cheek_ratio=float(structure["jaw_to_cheek_ratio"]),
        eye_to_face_ratio=float(structure["eye_to_face_ratio"]),
        mouth_to_face_ratio=float(structure["mouth_to_face_ratio"]),
        face_shape=str(structure["face_shape"]),
        left_ear=left_ear,
        right_ear=right_ear,
        avg_ear=avg_ear,
        left_eye_open=left_ear >= ear_threshold,
        right_eye_open=right_ear >= ear_threshold,
        is_blinking=is_blinking,
        blink_count=blink_count,
        blink_rate_per_min=blink_rate,
        gaze_direction=gaze,
        mouth_aspect_ratio=float(emo_metrics["mouth_aspect_ratio"]),
        smile_score=float(emo_metrics["smile_score"]),
        brow_height_ratio=float(emo_metrics["brow_height_ratio"]),
        emotion=emotion,
        serious_look=bool(emo_metrics["serious_look"]),
    )


def build_screenshot_path(output_dir: str | Path, prefix: str = "capture") -> Path:
    """Create a Windows-safe timestamped PNG path inside output_dir."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return directory / f"{prefix}_{timestamp}.png"
