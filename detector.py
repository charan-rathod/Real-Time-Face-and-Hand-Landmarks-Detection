"""MediaPipe Holistic wrapper for face, hand, and body pose landmark detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from config import DetectorConfig
from utils import classify_gesture, count_fingers, extract_fingertips, extract_landmarks

try:
    import mediapipe as mp
except ImportError as exc:  # pragma: no cover - surfaced explicitly on broken installs
    mp = None  # type: ignore[assignment]
    _MEDIAPIPE_IMPORT_ERROR = exc
else:
    _MEDIAPIPE_IMPORT_ERROR = None


@dataclass
class DetectionResult:
    """Structured output returned for each processed video frame."""

    face_detected: bool = False
    left_hand_detected: bool = False
    right_hand_detected: bool = False
    pose_detected: bool = False

    face_landmarks: list[dict[str, float | int]] = field(default_factory=list)
    left_hand_landmarks: list[dict[str, float | int]] = field(default_factory=list)
    right_hand_landmarks: list[dict[str, float | int]] = field(default_factory=list)
    pose_landmarks: list[dict[str, float | int]] = field(default_factory=list)

    left_hand_fingertips: dict[str, dict[str, float | int]] = field(default_factory=dict)
    right_hand_fingertips: dict[str, dict[str, float | int]] = field(default_factory=dict)

    left_finger_count: int = 0
    right_finger_count: int = 0
    left_gesture: str = "None"
    right_gesture: str = "None"

    raw_results: Any = None


class HolisticDetector:
    """Wraps MediaPipe Holistic to detect face, left/right hands, and pose landmarks."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        if mp is None:
            raise ImportError(
                "MediaPipe is not installed or failed to import. "
                "Install compatible dependencies with: pip install -r requirements.txt"
            ) from _MEDIAPIPE_IMPORT_ERROR

        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "holistic"):
            raise RuntimeError(
                f"Installed mediapipe ({getattr(mp, '__version__', 'unknown')}) does not expose "
                "mp.solutions.holistic. Use mediapipe==0.10.21 on Python 3.11 or 3.12."
            )

        self.config = config or DetectorConfig()
        self._mp_holistic = mp.solutions.holistic
        self._holistic = self._mp_holistic.Holistic(
            static_image_mode=self.config.static_image_mode,
            model_complexity=self.config.model_complexity,
            smooth_landmarks=self.config.smooth_landmarks,
            enable_segmentation=self.config.enable_segmentation,
            refine_face_landmarks=self.config.refine_face_landmarks,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

    def process(self, frame_bgr: np.ndarray, detect_pose: bool = True) -> DetectionResult:
        """Run MediaPipe Holistic inference on a BGR OpenCV frame.

        Note: OpenCV captures frames in BGR channel order, whereas MediaPipe
        requires RGB channel order. Converting BGR -> RGB is mandatory for
        accurate landmark detection.
        """
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            raise ValueError("Input frame must be a non-empty NumPy image array.")

        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(
                f"Expected a 3-channel BGR image (H, W, 3), got shape {frame_bgr.shape}."
            )

        height, width = frame_bgr.shape[:2]

        # OpenCV uses BGR; MediaPipe expects RGB.
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        raw = self._holistic.process(frame_rgb)
        frame_rgb.flags.writeable = True

        face_lms = extract_landmarks(raw.face_landmarks, width, height)
        left_lms = extract_landmarks(raw.left_hand_landmarks, width, height)
        right_lms = extract_landmarks(raw.right_hand_landmarks, width, height)
        pose_lms = extract_landmarks(raw.pose_landmarks, width, height) if detect_pose else []

        left_count, _ = count_fingers(raw.left_hand_landmarks, handedness="Left")
        right_count, _ = count_fingers(raw.right_hand_landmarks, handedness="Right")

        return DetectionResult(
            face_detected=len(face_lms) > 0,
            left_hand_detected=len(left_lms) > 0,
            right_hand_detected=len(right_lms) > 0,
            pose_detected=detect_pose and len(pose_lms) > 0,
            face_landmarks=face_lms,
            left_hand_landmarks=left_lms,
            right_hand_landmarks=right_lms,
            pose_landmarks=pose_lms,
            left_hand_fingertips=extract_fingertips(raw.left_hand_landmarks, width, height),
            right_hand_fingertips=extract_fingertips(raw.right_hand_landmarks, width, height),
            left_finger_count=left_count,
            right_finger_count=right_count,
            left_gesture=classify_gesture(raw.left_hand_landmarks, handedness="Left"),
            right_gesture=classify_gesture(raw.right_hand_landmarks, handedness="Right"),
            raw_results=raw,
        )

    def close(self) -> None:
        """Release MediaPipe graph resources."""
        if getattr(self, "_holistic", None) is not None:
            self._holistic.close()
            self._holistic = None

    def __enter__(self) -> "HolisticDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
