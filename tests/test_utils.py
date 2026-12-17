"""Unit tests for FPS calculation, coordinate mapping, finger counting, and gestures."""

from pathlib import Path

import pytest

from utils import (
    FINGER_NAMES,
    FPSTracker,
    LandmarkPoint,
    build_screenshot_path,
    calculate_fps,
    classify_gesture,
    count_fingers,
    extract_fingertips,
    extract_landmarks,
    normalized_to_pixel,
)


def _make_hand_landmarks(
    thumb_open: bool = False,
    index_open: bool = False,
    middle_open: bool = False,
    ring_open: bool = False,
    pinky_open: bool = False,
    handedness: str = "Right",
    thumbs_up_pose: bool = False,
) -> list[LandmarkPoint]:
    """Build 21 synthetic hand landmarks matching MediaPipe's hand topology."""
    if thumbs_up_pose:
        # Rotated sideways fist with thumb pointing straight up.
        pts = [LandmarkPoint(0.40, 0.62) for _ in range(21)]
        pts[0] = LandmarkPoint(0.36, 0.64)   # wrist
        pts[1] = LandmarkPoint(0.40, 0.56)   # thumb_cmc
        pts[2] = LandmarkPoint(0.43, 0.48)   # thumb_mcp
        pts[3] = LandmarkPoint(0.44, 0.36)   # thumb_ip
        pts[4] = LandmarkPoint(0.44, 0.22)   # thumb_tip (high above wrist & mcp)

        # Curled fingers pointing sideways (tip.y >= pip.y)
        pts[5], pts[6], pts[7], pts[8] = (
            LandmarkPoint(0.50, 0.52),
            LandmarkPoint(0.58, 0.52),
            LandmarkPoint(0.53, 0.54),
            LandmarkPoint(0.49, 0.55),
        )
        pts[9], pts[10], pts[11], pts[12] = (
            LandmarkPoint(0.50, 0.58),
            LandmarkPoint(0.58, 0.58),
            LandmarkPoint(0.53, 0.60),
            LandmarkPoint(0.49, 0.61),
        )
        pts[13], pts[14], pts[15], pts[16] = (
            LandmarkPoint(0.50, 0.64),
            LandmarkPoint(0.57, 0.64),
            LandmarkPoint(0.52, 0.66),
            LandmarkPoint(0.48, 0.67),
        )
        pts[17], pts[18], pts[19], pts[20] = (
            LandmarkPoint(0.50, 0.70),
            LandmarkPoint(0.56, 0.70),
            LandmarkPoint(0.52, 0.72),
            LandmarkPoint(0.48, 0.73),
        )
        return pts

    is_left = handedness.lower() == "left"
    pts = [LandmarkPoint(0.5, 0.85) for _ in range(21)]
    pts[0] = LandmarkPoint(0.50, 0.85)  # wrist

    index_x = 0.56 if is_left else 0.44
    middle_x = 0.50
    ring_x = 0.44 if is_left else 0.56
    pinky_x = 0.38 if is_left else 0.62

    # Thumb (landmarks 1..4)
    sign = 1.0 if is_left else -1.0
    pts[1] = LandmarkPoint(0.50 + sign * 0.06, 0.78)
    pts[2] = LandmarkPoint(0.50 + sign * 0.10, 0.69)
    if thumb_open:
        pts[3] = LandmarkPoint(0.50 + sign * 0.15, 0.62)
        pts[4] = LandmarkPoint(0.50 + sign * 0.22, 0.56)
    else:
        pts[3] = LandmarkPoint(0.50 + sign * 0.08, 0.64)
        pts[4] = LandmarkPoint(0.50 + sign * 0.02, 0.65)

    def set_finger(base_idx: int, x: float, is_open: bool) -> None:
        pts[base_idx] = LandmarkPoint(x, 0.62)      # MCP
        pts[base_idx + 1] = LandmarkPoint(x, 0.50)  # PIP
        if is_open:
            pts[base_idx + 2] = LandmarkPoint(x, 0.38)  # DIP
            pts[base_idx + 3] = LandmarkPoint(x, 0.26)  # TIP (above PIP)
        else:
            pts[base_idx + 2] = LandmarkPoint(x, 0.57)  # DIP
            pts[base_idx + 3] = LandmarkPoint(x, 0.64)  # TIP (below PIP)

    set_finger(5, index_x, index_open)
    set_finger(9, middle_x, middle_open)
    set_finger(13, ring_x, ring_open)
    set_finger(17, pinky_x, pinky_open)
    return pts


def test_calculate_fps_handles_normal_and_zero_delta() -> None:
    assert calculate_fps(1.0, 1.05) == pytest.approx(20.0)
    assert calculate_fps(2.0, 2.0) == 0.0
    assert calculate_fps(2.0, 1.5, previous_fps=15.0) == 15.0


def test_calculate_fps_smoothing() -> None:
    smoothed = calculate_fps(1.0, 1.05, previous_fps=10.0, smoothing=0.8)
    # 0.8 * 10.0 + 0.2 * 20.0 = 12.0
    assert smoothed == pytest.approx(12.0)


def test_fps_tracker_updates_safely() -> None:
    tracker = FPSTracker(smoothing=0.0)
    assert tracker.update(10.0) == 0.0
    assert tracker.update(10.04) == pytest.approx(25.0)
    assert tracker.update(10.04) == pytest.approx(25.0)


def test_normalized_to_pixel_conversion_and_clamping() -> None:
    assert normalized_to_pixel(0.5, 0.25, 800, 600) == (400, 150)
    assert normalized_to_pixel(0.0, 0.0, 800, 600) == (0, 0)
    assert normalized_to_pixel(1.2, -0.5, 800, 600) == (799, 0)

    with pytest.raises(ValueError):
        normalized_to_pixel(0.5, 0.5, 0, 600)


def test_extract_landmarks_and_fingertips() -> None:
    assert extract_landmarks(None) == []
    pts = _make_hand_landmarks(thumb_open=True, index_open=True)
    extracted = extract_landmarks(pts, frame_width=800, frame_height=600)
    assert len(extracted) == 21
    assert extracted[0]["index"] == 0
    assert "px" in extracted[0] and "py" in extracted[0]

    tips = extract_fingertips(pts, frame_width=800, frame_height=600)
    assert set(tips.keys()) == set(FINGER_NAMES)
    assert tips["Index"]["index"] == 8
    assert extract_fingertips(pts[:10]) == {}


@pytest.mark.parametrize("handedness", ["Right", "Left"])
def test_count_fingers_and_gestures_for_both_hands(handedness: str) -> None:
    open_palm = _make_hand_landmarks(True, True, True, True, True, handedness=handedness)
    count, states = count_fingers(open_palm, handedness=handedness)
    assert count == 5
    assert all(states.values())
    assert classify_gesture(open_palm, handedness=handedness) == "Open Palm"

    fist = _make_hand_landmarks(False, False, False, False, False, handedness=handedness)
    count, _ = count_fingers(fist, handedness=handedness)
    assert count == 0
    assert classify_gesture(fist, handedness=handedness) == "Closed Fist"

    peace = _make_hand_landmarks(False, True, True, False, False, handedness=handedness)
    count, _ = count_fingers(peace, handedness=handedness)
    assert count == 2
    assert classify_gesture(peace, handedness=handedness) == "Peace Sign"


def test_thumbs_up_and_partial_landmarks() -> None:
    thumbs_up = _make_hand_landmarks(thumbs_up_pose=True)
    count, states = count_fingers(thumbs_up, handedness="Right")
    assert count == 1
    assert states["Thumb"] is True
    assert classify_gesture(thumbs_up, handedness="Right") == "Thumbs Up"

    three = _make_hand_landmarks(False, True, True, True, False)
    assert classify_gesture(three) == "3 Fingers"

    assert count_fingers(None) == (0, {name: False for name in FINGER_NAMES})
    assert classify_gesture(None) == "None"


def test_build_screenshot_path(tmp_path: Path) -> None:
    target_dir = tmp_path / "shots"
    path = build_screenshot_path(target_dir, prefix="test")
    assert target_dir.exists()
    assert path.parent == target_dir
    assert path.name.startswith("test_")
    assert path.suffix == ".png"
