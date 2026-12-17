"""MediaPipe Holistic wrapper integrating all AI Human Interaction System modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from config import (
    DetectorConfig,
    DrowsinessConfig,
    ExpressionModelConfig,
    MouseConfig,
    PostureConfig,
    SignLanguageConfig,
)
from drowsiness import DrowsinessMonitor, DrowsinessResult
from expression_model import ExpressionClassifier, ExpressionPrediction
from lip_reader import LipReader, LipReadingResult
from posture import PostureMonitor, PostureResult
from sign_language import SignLanguageRecognizer, SignRecognitionResult
from utils import (
    BlinkTracker,
    FaceAnalysis,
    HandAnalysis,
    analyze_face,
    analyze_hand,
    extract_fingertips,
    extract_landmarks,
)
from virtual_mouse import MouseAction, MouseBackend, NullMouseBackend, VirtualMouseController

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

    left_hand_analysis: HandAnalysis = field(default_factory=HandAnalysis)
    right_hand_analysis: HandAnalysis = field(default_factory=HandAnalysis)
    face_analysis: FaceAnalysis = field(default_factory=FaceAnalysis)

    expression: ExpressionPrediction = field(default_factory=ExpressionPrediction)
    drowsiness: DrowsinessResult = field(default_factory=DrowsinessResult)
    left_sign: SignRecognitionResult = field(default_factory=SignRecognitionResult)
    right_sign: SignRecognitionResult = field(default_factory=SignRecognitionResult)
    posture: PostureResult = field(default_factory=PostureResult)
    mouse_action: MouseAction = field(default_factory=MouseAction)
    lip_reading: LipReadingResult = field(default_factory=LipReadingResult)

    raw_results: Any = None


class HolisticDetector:
    """Wraps MediaPipe Holistic + ML expression, drowsiness, sign, posture, and mouse modules."""

    def __init__(
        self,
        config: DetectorConfig | None = None,
        drowsiness_config: DrowsinessConfig | None = None,
        posture_config: PostureConfig | None = None,
        sign_config: SignLanguageConfig | None = None,
        mouse_config: MouseConfig | None = None,
        expression_config: ExpressionModelConfig | None = None,
        mouse_backend: MouseBackend | None = None,
    ) -> None:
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
        self._blink_tracker = BlinkTracker(
            ear_threshold=self.config.ear_threshold,
            window_seconds=self.config.blink_window_seconds,
        )
        self._drowsiness = DrowsinessMonitor(drowsiness_config or DrowsinessConfig())
        self._posture = PostureMonitor(posture_config or PostureConfig())
        sign_cfg = sign_config or SignLanguageConfig()
        self._left_sign = SignLanguageRecognizer(sign_cfg.stability_frames)
        self._right_sign = SignLanguageRecognizer(sign_cfg.stability_frames)
        self._expression = ExpressionClassifier(
            (expression_config or ExpressionModelConfig()).model_path
        )
        self._lip_reader = LipReader()
        self._mouse = VirtualMouseController(
            config=mouse_config or MouseConfig(),
            backend=mouse_backend if mouse_backend is not None else NullMouseBackend(),
        )

        self._holistic = self._mp_holistic.Holistic(
            static_image_mode=self.config.static_image_mode,
            model_complexity=self.config.model_complexity,
            smooth_landmarks=self.config.smooth_landmarks,
            enable_segmentation=self.config.enable_segmentation,
            refine_face_landmarks=self.config.refine_face_landmarks,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

    @property
    def mouse_enabled(self) -> bool:
        return self._mouse.enabled

    def toggle_mouse(self) -> bool:
        return self._mouse.toggle()

    def reset_session(self) -> None:
        self._blink_tracker = BlinkTracker(
            ear_threshold=self.config.ear_threshold,
            window_seconds=self.config.blink_window_seconds,
        )
        self._drowsiness.reset()
        self._posture.reset()
        self._left_sign.reset()
        self._right_sign.reset()
        self._lip_reader.reset()

    def process(self, frame_bgr: np.ndarray, detect_pose: bool = True) -> DetectionResult:
        """Run MediaPipe Holistic inference and all interaction modules on a BGR frame."""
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

        left_analysis = analyze_hand(
            raw.left_hand_landmarks,
            handedness="Left",
            frame_width=width,
            frame_height=height,
        )
        right_analysis = analyze_hand(
            raw.right_hand_landmarks,
            handedness="Right",
            frame_width=width,
            frame_height=height,
        )
        face_analysis = analyze_face(
            raw.face_landmarks,
            ear_threshold=self.config.ear_threshold,
            blink_tracker=self._blink_tracker,
            frame_width=width,
            frame_height=height,
        )
        expression_pred = self._expression.predict(
            raw.face_landmarks,
            frame_width=width,
            frame_height=height,
        )
        drowsiness_res = self._drowsiness.update(
            avg_ear=face_analysis.avg_ear,
            mouth_aspect_ratio=face_analysis.mouth_aspect_ratio,
            face_detected=face_analysis.detected,
        )
        left_sign = self._left_sign.update(
            raw.left_hand_landmarks,
            handedness="Left",
            frame_width=width,
            frame_height=height,
        )
        right_sign = self._right_sign.update(
            raw.right_hand_landmarks,
            handedness="Right",
            frame_width=width,
            frame_height=height,
        )
        posture_res = (
            self._posture.update(raw.pose_landmarks, frame_width=width, frame_height=height)
            if detect_pose
            else PostureResult(
                detected=False,
                posture="Disabled",
                knee_angle=0.0,
                squat_count=self._posture.squat_count,
            )
        )

        # Prefer right hand for virtual mouse control, fallback to left hand.
        mouse_hand = raw.right_hand_landmarks if right_analysis.detected else raw.left_hand_landmarks
        mouse_handedness = "Right" if right_analysis.detected else "Left"
        mouse_action = self._mouse.update(
            mouse_hand,
            handedness=mouse_handedness,
            frame_width=width,
            frame_height=height,
        )
        lip_reading = self._lip_reader.update(
            raw.face_landmarks,
            frame_width=width,
            frame_height=height,
        )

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
            left_finger_count=left_analysis.finger_count,
            right_finger_count=right_analysis.finger_count,
            left_gesture=left_analysis.gesture,
            right_gesture=right_analysis.gesture,
            left_hand_analysis=left_analysis,
            right_hand_analysis=right_analysis,
            face_analysis=face_analysis,
            expression=expression_pred,
            drowsiness=drowsiness_res,
            left_sign=left_sign,
            right_sign=right_sign,
            posture=posture_res,
            mouse_action=mouse_action,
            lip_reading=lip_reading,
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
