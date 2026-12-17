"""Unit tests for FPS calculation, coordinate mapping, finger counting, and gestures."""

from pathlib import Path

import pytest

from utils import (
    BlinkTracker,
    FINGER_NAMES,
    FPSTracker,
    LEFT_EYE_EAR_IDS,
    LEFT_IRIS_CENTER_ID,
    LandmarkPoint,
    RIGHT_EYE_EAR_IDS,
    RIGHT_IRIS_CENTER_ID,
    analyze_face,
    analyze_face_structure,
    analyze_hand,
    build_screenshot_path,
    calculate_fps,
    classify_emotion,
    classify_gesture,
    compute_eye_aspect_ratio,
    count_fingers,
    estimate_gaze_direction,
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


def _make_face_landmarks(
    face_width: float = 0.36,
    face_height: float = 0.48,
    jaw_width: float = 0.28,
    ear: float = 0.30,
    mouth_open: float = 0.01,
    mouth_width: float = 0.12,
    corner_lift: float = 0.0,
    brow_offset: float = 0.045,
    inner_brow_gap: float = 0.06,
    iris_h_offset: float = 0.0,
    iris_v_offset: float = 0.0,
) -> list[LandmarkPoint]:
    """Construct 478 synthetic face+iris landmarks for geometric metric tests."""
    pts = [LandmarkPoint(0.5, 0.5) for _ in range(478)]

    # Face boundary (top 10, bottom 152, cheeks 234/454, jaw 172/397)
    pts[10] = LandmarkPoint(0.5, 0.5 - face_height / 2.0)
    pts[152] = LandmarkPoint(0.5, 0.5 + face_height / 2.0)
    pts[234] = LandmarkPoint(0.5 - face_width / 2.0, 0.5)
    pts[454] = LandmarkPoint(0.5 + face_width / 2.0, 0.5)
    pts[172] = LandmarkPoint(0.5 - jaw_width / 2.0, 0.65)
    pts[397] = LandmarkPoint(0.5 + jaw_width / 2.0, 0.65)

    # Eyes (inter-ocular outer 33..263 = 0.24)
    def set_eye(ids: tuple[int, int, int, int, int, int], cx: float, cy: float, top_id: int, bot_id: int, iris_id: int) -> None:
        ew = 0.06
        eh = ear * ew
        p0, p1, p2, p3, p4, p5 = ids
        pts[p0] = LandmarkPoint(cx - ew / 2.0, cy)
        pts[p3] = LandmarkPoint(cx + ew / 2.0, cy)
        pts[p1] = LandmarkPoint(cx - ew / 6.0, cy - eh / 2.0)
        pts[p2] = LandmarkPoint(cx + ew / 6.0, cy - eh / 2.0)
        pts[p5] = LandmarkPoint(cx - ew / 6.0, cy + eh / 2.0)
        pts[p4] = LandmarkPoint(cx + ew / 6.0, cy + eh / 2.0)
        pts[top_id] = LandmarkPoint(cx, cy - eh / 2.0)
        pts[bot_id] = LandmarkPoint(cx, cy + eh / 2.0)
        pts[iris_id] = LandmarkPoint(cx + iris_h_offset * ew, cy + iris_v_offset * eh)

    set_eye(LEFT_EYE_EAR_IDS, 0.41, 0.42, 159, 145, LEFT_IRIS_CENTER_ID)
    set_eye(RIGHT_EYE_EAR_IDS, 0.59, 0.42, 386, 374, RIGHT_IRIS_CENTER_ID)
    # Outer eye corners used for inter-ocular distance
    pts[33] = LandmarkPoint(0.38, 0.42)
    pts[263] = LandmarkPoint(0.62, 0.42)

    # Eyebrows
    pts[105] = LandmarkPoint(0.41, 0.42 - brow_offset)
    pts[334] = LandmarkPoint(0.59, 0.42 - brow_offset)
    pts[107] = LandmarkPoint(0.5 - inner_brow_gap / 2.0, 0.42 - brow_offset)
    pts[336] = LandmarkPoint(0.5 + inner_brow_gap / 2.0, 0.42 - brow_offset)

    # Mouth (center at y=0.62)
    mouth_cy = 0.62
    pts[13] = LandmarkPoint(0.5, mouth_cy - mouth_open / 2.0)
    pts[14] = LandmarkPoint(0.5, mouth_cy + mouth_open / 2.0)
    pts[0] = LandmarkPoint(0.5, mouth_cy - mouth_open / 2.0 - 0.012)
    pts[17] = LandmarkPoint(0.5, mouth_cy + mouth_open / 2.0 + 0.012)
    pts[61] = LandmarkPoint(0.5 - mouth_width / 2.0, mouth_cy - corner_lift)
    pts[291] = LandmarkPoint(0.5 + mouth_width / 2.0, mouth_cy - corner_lift)

    return pts


def test_analyze_hand_pinch_and_finger_breakdown() -> None:
    open_palm = _make_hand_landmarks(True, True, True, True, True)
    res_open = analyze_hand(open_palm)
    assert res_open.detected is True
    assert res_open.finger_count == 5
    assert res_open.open_fingers == list(FINGER_NAMES)
    assert "All 5 fingers" in res_open.hand_state

    # Pinching hand: thumb tip near index tip, middle/ring/pinky closed
    pinch = _make_hand_landmarks(True, True, False, False, False)
    pinch[4] = LandmarkPoint(0.44, 0.36)
    pinch[8] = LandmarkPoint(0.445, 0.365)
    res_pinch = analyze_hand(pinch)
    assert res_pinch.is_pinching is True
    assert "Pinching" in res_pinch.hand_state


def test_face_structure_and_ratios() -> None:
    oval = _make_face_landmarks(face_width=0.36, face_height=0.48, jaw_width=0.28)
    s_oval = analyze_face_structure(oval)
    assert s_oval["face_shape"] == "Oval"
    assert s_oval["face_aspect_ratio"] == pytest.approx(0.48 / 0.36)

    round_face = _make_face_landmarks(face_width=0.42, face_height=0.46, jaw_width=0.32)
    assert analyze_face_structure(round_face)["face_shape"] == "Round"

    long_face = _make_face_landmarks(face_width=0.30, face_height=0.48, jaw_width=0.24)
    assert analyze_face_structure(long_face)["face_shape"] == "Oblong / Long"


def test_ear_blink_tracker_and_rate() -> None:
    face_open = _make_face_landmarks(ear=0.32)
    face_closed = _make_face_landmarks(ear=0.14)
    assert compute_eye_aspect_ratio(face_open, LEFT_EYE_EAR_IDS) == pytest.approx(0.32)
    assert compute_eye_aspect_ratio(face_closed, LEFT_EYE_EAR_IDS) == pytest.approx(0.14)

    tracker = BlinkTracker(ear_threshold=0.21, min_closed_frames=1, window_seconds=60.0)
    assert tracker.update(0.32, current_time=0.0) == (False, 0, 0.0)
    # Close eyes for 2 frames then open -> counts 1 blink
    assert tracker.update(0.14, current_time=1.0)[0] is True
    assert tracker.update(0.14, current_time=1.05)[0] is True
    blinking, count, rate = tracker.update(0.32, current_time=15.0)
    assert blinking is False
    assert count == 1
    assert rate == pytest.approx(4.0)


def test_gaze_direction_and_emotions() -> None:
    center = _make_face_landmarks()
    assert estimate_gaze_direction(center) == "Center"

    left = _make_face_landmarks(iris_h_offset=-0.25)
    assert estimate_gaze_direction(left) == "Looking Left"

    right = _make_face_landmarks(iris_h_offset=0.25)
    assert estimate_gaze_direction(right) == "Looking Right"

    laughing = _make_face_landmarks(mouth_open=0.045, mouth_width=0.15, corner_lift=0.012)
    assert classify_emotion(laughing)[0] == "Laughing"

    smiling = _make_face_landmarks(mouth_open=0.01, mouth_width=0.14, corner_lift=0.012)
    assert classify_emotion(smiling)[0] == "Happy / Smiling"

    sad = _make_face_landmarks(mouth_open=0.008, mouth_width=0.11, corner_lift=-0.012, brow_offset=0.035)
    assert classify_emotion(sad)[0] == "Sad"

    serious = _make_face_landmarks(mouth_open=0.005, mouth_width=0.11, corner_lift=0.0, brow_offset=0.025, inner_brow_gap=0.045)
    emo, meta = classify_emotion(serious)
    assert emo == "Serious Look"
    assert meta["serious_look"] is True

    neutral = _make_face_landmarks(mouth_open=0.01, mouth_width=0.12, corner_lift=0.0, brow_offset=0.052, inner_brow_gap=0.075)
    assert classify_emotion(neutral)[0] == "Neutral"

    analyzed = analyze_face(laughing)
    assert analyzed.detected is True
    assert analyzed.emotion == "Laughing"
    assert analyzed.left_eye_open is True


def test_non_square_aspect_ratio_calibration() -> None:
    # A 16:9 frame (1920x1080) compresses normalized x by 16/9 compared to y.
    aspect = 1920.0 / 1080.0
    oval_16_9 = _make_face_landmarks(
        face_width=0.36 / aspect,
        face_height=0.48,
        jaw_width=0.28 / aspect,
    )
    analyzed = analyze_face(oval_16_9, frame_width=1920, frame_height=1080)
    assert analyzed.face_shape == "Oval"
    assert analyzed.face_aspect_ratio == pytest.approx(0.48 / 0.36, rel=1e-2)
