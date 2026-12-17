"""Automated tests for HolisticDetector, LandmarkDrawer, WebcamStream, and CLI args."""

import numpy as np
import pytest

from camera import CameraError, WebcamStream
from config import DEFAULT_CONFIG, DetectorConfig
from detector import DetectionResult, HolisticDetector
from drawing import LandmarkDrawer
from main import parse_args


def test_detector_initializes_and_processes_blank_frame() -> None:
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    with HolisticDetector(DetectorConfig(model_complexity=0)) as detector:
        result = detector.process(frame, detect_pose=True)
        assert isinstance(result, DetectionResult)
        assert result.face_detected is False
        assert result.left_hand_detected is False
        assert result.right_hand_detected is False
        assert result.pose_detected is False
        assert result.left_gesture == "None"
        assert result.right_gesture == "None"
        assert result.face_analysis.detected is False
        assert result.left_hand_analysis.hand_state == "Not detected"


def test_detector_rejects_invalid_frames() -> None:
    with HolisticDetector(DetectorConfig(model_complexity=0)) as detector:
        with pytest.raises(ValueError):
            detector.process(None)  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            detector.process(np.array([], dtype=np.uint8))

        with pytest.raises(ValueError):
            detector.process(np.zeros((100, 100), dtype=np.uint8))


def test_drawer_renders_hud_safely_without_detections() -> None:
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    result = DetectionResult()
    drawer = LandmarkDrawer(DEFAULT_CONFIG.drawing)

    untouched = drawer.draw_landmarks(frame.copy(), result, draw_landmarks=False, draw_pose=False)
    assert np.array_equal(untouched, frame)

    rendered = drawer.draw_hud(
        frame.copy(),
        result,
        fps=30.0,
        show_fps=True,
        draw_landmarks=True,
        draw_pose=True,
        status_message="Screenshot saved: capture.png",
    )
    assert rendered.shape == frame.shape
    assert np.any(rendered > 0)


def test_camera_error_handling_for_invalid_state() -> None:
    with pytest.raises(CameraError):
        WebcamStream(camera_index=-1).open()

    stream = WebcamStream(camera_index=0)
    with pytest.raises(CameraError):
        stream.read()


def test_parse_args_defaults_and_overrides() -> None:
    defaults = parse_args([])
    assert defaults.camera == DEFAULT_CONFIG.camera.camera_index
    assert defaults.width == DEFAULT_CONFIG.camera.frame_width
    assert defaults.height == DEFAULT_CONFIG.camera.frame_height
    assert defaults.no_flip is False

    custom = parse_args(["--camera", "1", "--width", "1280", "--height", "720", "--no-flip"])
    assert custom.camera == 1
    assert custom.width == 1280
    assert custom.height == 720
    assert custom.no_flip is True
