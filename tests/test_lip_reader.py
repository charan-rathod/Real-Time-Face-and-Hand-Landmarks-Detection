"""Tests for visual lip-movement speech detection, visemes, and experimental lip words."""

from lip_reader import LipReader, classify_viseme
from tests.test_utils import _make_face_landmarks


def test_viseme_classification() -> None:
    assert classify_viseme(0.02, 0.50) == "Closed (M / B / P)"
    assert classify_viseme(0.12, 0.36) == "Rounded (O / OO)"
    assert classify_viseme(0.28, 0.52) == "Wide Open (A / AH)"
    assert classify_viseme(0.10, 0.58) == "Spread (E / EE)"


def test_lip_reader_detects_speaking_and_experimental_commands() -> None:
    reader = LipReader(window_size=6, activity_threshold=0.015)

    # No face
    assert reader.update(None).detected is False

    # Still mouth -> Silent
    closed = _make_face_landmarks(mouth_open=0.003, mouth_width=0.12)
    for _ in range(4):
        res_still = reader.update(closed)
    assert res_still.detected is True
    assert res_still.is_speaking is False
    assert "Silent" in res_still.status

    # Dynamic sequence simulating "HELLO" (wide opening + pause back to closed)
    open_wide = _make_face_landmarks(mouth_open=0.045, mouth_width=0.13)
    mid = _make_face_landmarks(mouth_open=0.020, mouth_width=0.12)
    for frame in (closed, mid, open_wide, open_wide, mid, closed, closed, closed, closed, closed, closed):
        res = reader.update(frame)

    assert res.experimental_word in ("HELLO", "BYE / STOP", "YES")
    assert res.lip_words_detected >= 1

    # Rounded lip sequence -> "NO / OH"
    reader.reset()
    rounded = _make_face_landmarks(mouth_open=0.018, mouth_width=0.085)
    for frame in (closed, rounded, rounded, rounded, closed, closed, closed, closed, closed, closed):
        res_no = reader.update(frame)
    assert res_no.experimental_word == "NO / OH"
