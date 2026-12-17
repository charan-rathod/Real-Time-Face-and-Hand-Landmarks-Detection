"""Tests for virtual mouse, drowsiness, ML expressions, sign language, posture, and analytics."""

from pathlib import Path

import pytest

from analytics import SessionAnalytics
from config import DrowsinessConfig, MouseConfig, PostureConfig
from detector import DetectionResult
from drowsiness import DrowsinessMonitor
from expression_model import EXPRESSION_CLASSES, ExpressionClassifier, train_expression_pipeline
from posture import PostureMonitor, calculate_joint_angle
from sign_language import SignLanguageRecognizer, classify_static_sign
from tests.test_utils import _make_face_landmarks, _make_hand_landmarks
from utils import LandmarkPoint
from virtual_mouse import NullMouseBackend, VirtualMouseController


def test_virtual_mouse_move_click_and_scroll() -> None:
    backend = NullMouseBackend(width=1920, height=1080)
    mouse = VirtualMouseController(
        config=MouseConfig(smoothing=1.0, click_cooldown_seconds=0.4, scroll_cooldown_seconds=0.1),
        backend=backend,
        enabled=False,
    )

    # Disabled by default
    pointing = _make_hand_landmarks(False, True, False, False, False)
    res_off = mouse.update(pointing, current_time=1.0)
    assert res_off.enabled is False
    assert backend.moves == []

    # Enable and move cursor
    assert mouse.toggle() is True
    res_move = mouse.update(pointing, current_time=1.1)
    assert res_move.action == "Move"
    assert len(backend.moves) == 1

    # Left click via Thumb + Index pinch
    pinch_left = _make_hand_landmarks(True, True, False, False, False)
    pinch_left[4] = LandmarkPoint(0.44, 0.30)
    pinch_left[8] = LandmarkPoint(0.445, 0.305)
    res_lclick = mouse.update(pinch_left, current_time=2.0)
    assert res_lclick.action == "Left Click"
    assert backend.left_clicks == 1

    # Right click via Thumb + Middle pinch after cooldown
    pinch_right = _make_hand_landmarks(False, True, True, False, False)
    pinch_right[4] = LandmarkPoint(0.50, 0.30)
    pinch_right[12] = LandmarkPoint(0.505, 0.305)
    # Index + Middle open triggers scroll mode unless one of them is tucked; fold index slightly
    pinch_right[8] = LandmarkPoint(0.44, 0.64)
    res_rclick = mouse.update(pinch_right, current_time=3.0)
    assert res_rclick.action == "Right Click"
    assert backend.right_clicks == 1

    # Scroll mode via Peace Sign moving up
    peace = _make_hand_landmarks(False, True, True, False, False)
    res_anchor = mouse.update(peace, current_time=4.0)
    assert res_anchor.action == "Scroll Ready"
    peace_up = _make_hand_landmarks(False, True, True, False, False)
    peace_up[8] = LandmarkPoint(peace_up[8].x, peace_up[8].y - 0.12)
    res_scroll = mouse.update(peace_up, current_time=4.3)
    assert res_scroll.action == "Scroll Up"
    assert backend.scrolls == [120]


def test_drowsiness_eye_closure_and_yawning() -> None:
    mon = DrowsinessMonitor(
        DrowsinessConfig(
            ear_threshold=0.21,
            eye_closed_alert_seconds=1.0,
            yawn_mar_threshold=0.50,
            yawn_min_duration_seconds=0.4,
            yawn_alert_count=2,
        )
    )

    assert mon.update(0.30, 0.10, True, current_time=0.0).status == "Alert"
    # Sustained closed eyes triggers DROWSY ALERT (Eyes)
    mon.update(0.15, 0.10, True, current_time=1.0)
    res_eyes = mon.update(0.15, 0.10, True, current_time=2.2)
    assert res_eyes.is_drowsy is True
    assert "Eyes" in res_eyes.status

    # Open eyes, then yawn twice
    assert mon.update(0.30, 0.10, True, current_time=3.0).is_drowsy is False
    mon.update(0.30, 0.62, True, current_time=4.0)
    res_y1 = mon.update(0.30, 0.62, True, current_time=4.6)
    assert res_y1.is_yawning is True
    assert res_y1.yawn_count == 1

    # Close mouth, then second yawn triggers yawn drowsiness alert
    mon.update(0.30, 0.10, True, current_time=5.0)
    mon.update(0.30, 0.65, True, current_time=6.0)
    res_y2 = mon.update(0.30, 0.65, True, current_time=6.6)
    assert res_y2.yawn_count == 2
    assert res_y2.is_drowsy is True


def test_ml_expression_classifier_trains_saves_and_predicts(tmp_path: Path) -> None:
    model_file = tmp_path / "expr.joblib"
    clf = ExpressionClassifier(model_path=model_file)
    assert model_file.exists()

    # Reload from disk
    reloaded = ExpressionClassifier(model_path=model_file)
    assert set(reloaded.pipeline.classes_) == set(EXPRESSION_CLASSES)

    laugh = _make_face_landmarks(ear=0.24, mouth_open=0.055, mouth_width=0.15, corner_lift=0.011, brow_offset=0.050)
    pred_laugh = reloaded.predict(laugh)
    assert pred_laugh.label == "Laughing"
    assert pred_laugh.confidence > 0.5

    surprised = _make_face_landmarks(ear=0.36, mouth_open=0.048, mouth_width=0.11, corner_lift=0.0, brow_offset=0.072)
    pred_surprised = reloaded.predict(surprised)
    assert pred_surprised.label == "Surprised"

    sad = _make_face_landmarks(ear=0.24, mouth_open=0.006, mouth_width=0.108, corner_lift=-0.014, brow_offset=0.041, inner_brow_gap=0.053)
    pred_sad = reloaded.predict(sad)
    assert pred_sad.label == "Sad"

    assert reloaded.predict(None).label == "Unknown"


def test_sign_language_vocabulary_and_stability() -> None:
    hello = _make_hand_landmarks(True, True, True, True, True)
    yes = _make_hand_landmarks(False, False, False, False, False)
    peace = _make_hand_landmarks(False, True, True, False, False)
    one = _make_hand_landmarks(False, True, False, False, False)
    four = _make_hand_landmarks(False, True, True, True, True)
    ily = _make_hand_landmarks(True, True, False, False, True)
    call_me = _make_hand_landmarks(True, False, False, False, True)
    good = _make_hand_landmarks(thumbs_up_pose=True)

    assert classify_static_sign(hello) == "HELLO"
    assert classify_static_sign(yes) == "YES"
    assert classify_static_sign(peace) == "PEACE / V"
    assert classify_static_sign(one) == "ONE / POINT"
    assert classify_static_sign(four) == "FOUR"
    assert classify_static_sign(ily) == "I LOVE YOU"
    assert classify_static_sign(call_me) == "CALL ME"
    assert classify_static_sign(good) == "GOOD"

    # OK sign: Thumb + Index pinching, Middle/Ring/Pinky open
    ok = _make_hand_landmarks(True, True, True, True, True)
    ok[4] = LandmarkPoint(0.45, 0.45)
    ok[8] = LandmarkPoint(0.455, 0.455)
    assert classify_static_sign(ok) == "OK"

    rec = SignLanguageRecognizer(stability_frames=3)
    assert rec.update(hello).sign == "HELLO"
    assert rec.update(hello).confidence == 1.0


def _make_pose_landmarks(knee_bend: str = "standing", lower_visibility: float = 1.0) -> list[LandmarkPoint]:
    pts = [LandmarkPoint(0.5, 0.5, 0.0, visibility=1.0) for _ in range(33)]
    # Shoulders
    pts[11] = LandmarkPoint(0.42, 0.25, 0.0, 1.0)
    pts[12] = LandmarkPoint(0.58, 0.25, 0.0, 1.0)

    if knee_bend == "standing":
        # ~180 deg straight legs
        pts[23], pts[25], pts[27] = (
            LandmarkPoint(0.44, 0.50, 0.0, lower_visibility),
            LandmarkPoint(0.44, 0.72, 0.0, lower_visibility),
            LandmarkPoint(0.44, 0.94, 0.0, lower_visibility),
        )
        pts[24], pts[26], pts[28] = (
            LandmarkPoint(0.56, 0.50, 0.0, lower_visibility),
            LandmarkPoint(0.56, 0.72, 0.0, lower_visibility),
            LandmarkPoint(0.56, 0.94, 0.0, lower_visibility),
        )
    elif knee_bend == "squatting":
        # ~90 deg bent knees
        pts[23], pts[25], pts[27] = (
            LandmarkPoint(0.44, 0.62, 0.0, lower_visibility),
            LandmarkPoint(0.32, 0.62, 0.0, lower_visibility),
            LandmarkPoint(0.32, 0.90, 0.0, lower_visibility),
        )
        pts[24], pts[26], pts[28] = (
            LandmarkPoint(0.56, 0.62, 0.0, lower_visibility),
            LandmarkPoint(0.68, 0.62, 0.0, lower_visibility),
            LandmarkPoint(0.68, 0.90, 0.0, lower_visibility),
        )
    elif knee_bend == "sitting":
        # ~125 deg relaxed seated knee angle
        pts[23], pts[25], pts[27] = (
            LandmarkPoint(0.44, 0.56, 0.0, lower_visibility),
            LandmarkPoint(0.36, 0.64, 0.0, lower_visibility),
            LandmarkPoint(0.44, 0.90, 0.0, lower_visibility),
        )
        pts[24], pts[26], pts[28] = (
            LandmarkPoint(0.56, 0.56, 0.0, lower_visibility),
            LandmarkPoint(0.64, 0.64, 0.0, lower_visibility),
            LandmarkPoint(0.56, 0.90, 0.0, lower_visibility),
        )
    return pts


def test_posture_and_squat_counting() -> None:
    angle = calculate_joint_angle(LandmarkPoint(0.0, 0.0), LandmarkPoint(0.0, 1.0), LandmarkPoint(1.0, 1.0))
    assert angle == pytest.approx(90.0)

    mon = PostureMonitor(PostureConfig(min_visibility=0.4, squat_down_angle=115.0, squat_up_angle=155.0))
    assert mon.update(None).posture == "Not Detected"
    assert mon.update(_make_pose_landmarks("standing", lower_visibility=0.1)).posture == "Upper Body Only"

    r_stand = mon.update(_make_pose_landmarks("standing"))
    assert r_stand.posture == "Standing"
    assert r_stand.squat_count == 0

    r_sit = mon.update(_make_pose_landmarks("sitting"))
    assert r_sit.posture == "Sitting"

    r_squat = mon.update(_make_pose_landmarks("squatting"))
    assert r_squat.posture == "Squatting"
    assert r_squat.squat_stage == "DOWN"

    r_up = mon.update(_make_pose_landmarks("standing"))
    assert r_up.squat_count == 1
    assert r_up.squat_stage == "UP"


def test_session_analytics_export(tmp_path: Path) -> None:
    analytics = SessionAnalytics()
    res = DetectionResult(face_detected=True, left_gesture="Open Palm", right_gesture="Peace Sign")
    res.face_analysis.detected = True
    res.face_analysis.blink_count = 3
    res.face_analysis.blink_rate_per_min = 15.0
    res.expression.label = "Laughing"
    res.drowsiness.is_drowsy = True
    res.drowsiness.status = "DROWSY ALERT (Eyes)"
    res.drowsiness.yawn_count = 1
    res.posture.detected = True
    res.posture.posture = "Standing"
    res.posture.squat_count = 2
    res.mouse_action.action = "Left Click"

    analytics.record(res, fps=24.0)
    summary = analytics.summary()
    assert summary["total_frames"] == 1
    assert summary["blink_count"] == 3
    assert summary["drowsiness_alerts"] == 1
    assert summary["squat_count"] == 2
    assert summary["mouse_clicks"] == 1
    assert summary["emotion_counts"]["Laughing"] == 1

    paths = analytics.export(tmp_path)
    assert paths["json"].exists()
    assert paths["csv"].exists()
    assert paths["html"].exists()
    assert "AI Human Interaction System" in paths["html"].read_text(encoding="utf-8")
