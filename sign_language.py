"""Limited-vocabulary static hand sign language recognizer with temporal smoothing."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Sequence

from utils import _distance_2d, _get_landmark_sequence, count_fingers

SIGN_VOCABULARY: tuple[str, ...] = (
    "HELLO",
    "YES",
    "PEACE / V",
    "GOOD",
    "ONE / POINT",
    "THREE",
    "FOUR",
    "OK",
    "I LOVE YOU",
    "CALL ME",
)


@dataclass
class SignRecognitionResult:
    """Output of the limited-vocabulary hand sign recognizer."""

    detected: bool = False
    sign: str = "None"
    raw_sign: str = "None"
    confidence: float = 0.0


def classify_static_sign(
    landmark_list: Any,
    handedness: str = "Right",
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> str:
    """Classify a hand pose into a limited static vocabulary of 10 signs."""
    landmarks: Sequence[Any] = _get_landmark_sequence(landmark_list)
    if len(landmarks) < 21:
        return "None"

    aspect = (
        float(frame_width) / float(frame_height)
        if frame_width and frame_height and frame_height > 0
        else 1.0
    )
    count, states = count_fingers(landmarks, handedness=handedness, aspect=aspect)

    palm_scale = max(_distance_2d(landmarks[0], landmarks[9], aspect), 1e-6)
    thumb_index_dist = _distance_2d(landmarks[4], landmarks[8], aspect) / palm_scale

    t = states["Thumb"]
    i = states["Index"]
    m = states["Middle"]
    r = states["Ring"]
    p = states["Pinky"]

    # OK sign: Thumb and Index tips form a circle while Middle, Ring, Pinky stay open
    if thumb_index_dist < 0.35 and m and r and p:
        return "OK"

    if t and i and m and r and p:
        return "HELLO"

    if count == 0:
        return "YES"

    if t and i and not m and not r and p:
        return "I LOVE YOU"

    if t and not i and not m and not r and p:
        return "CALL ME"

    if t and not i and not m and not r and not p:
        if float(landmarks[4].y) < float(landmarks[2].y) - 0.04:
            return "GOOD"

    if not t and i and m and r and p:
        return "FOUR"

    if (i and m and r and not p) or (t and i and m and not r and not p):
        return "THREE"

    if i and m and not r and not p:
        return "PEACE / V"

    if not t and i and not m and not r and not p:
        return "ONE / POINT"

    return "Unknown"


class SignLanguageRecognizer:
    """Stabilizes static hand sign predictions across consecutive frames."""

    def __init__(self, stability_frames: int = 3) -> None:
        self.stability_frames = max(1, int(stability_frames))
        self._history: deque[str] = deque(maxlen=self.stability_frames)

    def reset(self) -> None:
        self._history.clear()

    def update(
        self,
        landmark_list: Any,
        handedness: str = "Right",
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> SignRecognitionResult:
        raw_sign = classify_static_sign(
            landmark_list,
            handedness=handedness,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        if raw_sign == "None":
            self._history.clear()
            return SignRecognitionResult(detected=False, sign="None", raw_sign="None", confidence=0.0)

        self._history.append(raw_sign)
        top_sign, top_count = Counter(self._history).most_common(1)[0]
        confidence = top_count / len(self._history)
        return SignRecognitionResult(
            detected=True,
            sign=top_sign,
            raw_sign=raw_sign,
            confidence=confidence,
        )
