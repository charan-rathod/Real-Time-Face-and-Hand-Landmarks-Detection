"""Visual lip-movement activity detection (Visual VAD), visemes, and experimental lip commands."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Sequence

from utils import _distance_2d, _get_landmark_sequence


@dataclass
class LipReadingResult:
    """Per-frame visual lip-movement speech analysis.

    Note: FaceMesh lip landmarks alone cannot transcribe arbitrary open-vocabulary
    speech; this provides Visual VAD (speaking vs. silent), mouth viseme state,
    and an experimental 4-word visual lip-command classifier.
    """

    detected: bool = False
    is_speaking: bool = False
    status: str = "No Face"
    viseme: str = "Unknown"
    lip_activity: float = 0.0
    mouth_open_ratio: float = 0.0
    mouth_width_ratio: float = 0.0
    experimental_word: str = "None"
    lip_words_detected: int = 0


def classify_viseme(mouth_open_ratio: float, mouth_width_ratio: float) -> str:
    """Classify instantaneous mouth shape into coarse speech viseme groups."""
    if mouth_open_ratio < 0.045:
        return "Closed (M / B / P)"
    if mouth_open_ratio >= 0.06 and mouth_width_ratio < 0.44:
        return "Rounded (O / OO)"
    if mouth_open_ratio >= 0.22 and mouth_width_ratio >= 0.44:
        return "Wide Open (A / AH)"
    if mouth_width_ratio >= 0.54:
        return "Spread (E / EE)"
    return "Mid Open"


class LipReader:
    """Tracks temporal lip kinematics from MediaPipe FaceMesh landmarks."""

    def __init__(self, window_size: int = 6, activity_threshold: float = 0.016) -> None:
        self.window_size = max(5, int(window_size))
        self.activity_threshold = float(activity_threshold)
        self._mar_hist: deque[float] = deque(maxlen=self.window_size)
        self._width_hist: deque[float] = deque(maxlen=self.window_size)
        self._utterance_mar: list[float] = []
        self._utterance_width: list[float] = []
        self._was_speaking = False
        self._last_word = "None"
        self._word_count = 0

    def reset(self) -> None:
        self._mar_hist.clear()
        self._width_hist.clear()
        self._utterance_mar.clear()
        self._utterance_width.clear()
        self._was_speaking = False
        self._last_word = "None"
        self._word_count = 0

    def update(
        self,
        landmark_list: Any,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> LipReadingResult:
        landmarks: Sequence[Any] = _get_landmark_sequence(landmark_list)
        if len(landmarks) < 468:
            self._mar_hist.clear()
            self._width_hist.clear()
            self._utterance_mar.clear()
            self._utterance_width.clear()
            self._was_speaking = False
            return LipReadingResult(
                detected=False,
                status="No Face",
                experimental_word=self._last_word,
                lip_words_detected=self._word_count,
            )

        aspect = (
            float(frame_width) / float(frame_height)
            if frame_width and frame_height and frame_height > 0
            else 1.0
        )

        inter_ocular = max(_distance_2d(landmarks[33], landmarks[263], aspect), 1e-6)
        mouth_width = max(_distance_2d(landmarks[61], landmarks[291], aspect), 1e-6)
        mouth_open = _distance_2d(landmarks[13], landmarks[14], aspect)

        mar = mouth_open / mouth_width
        width_ratio = mouth_width / inter_ocular
        viseme = classify_viseme(mar, width_ratio)

        self._mar_hist.append(mar)
        self._width_hist.append(width_ratio)

        activity = 0.0
        if len(self._mar_hist) >= 3:
            mar_list = list(self._mar_hist)
            deltas = [abs(mar_list[i] - mar_list[i - 1]) for i in range(1, len(mar_list))]
            mean_delta = sum(deltas) / len(deltas)
            mar_range = max(mar_list) - min(mar_list)
            activity = mean_delta + 0.5 * mar_range

        # Sustained wide yawn (>0.45 min opening) is excluded from speaking VAD
        is_yawn = len(self._mar_hist) >= 3 and min(self._mar_hist) > 0.45
        is_speaking = activity >= self.activity_threshold and not is_yawn

        if is_speaking:
            self._utterance_mar.append(mar)
            self._utterance_width.append(width_ratio)
            self._was_speaking = True
        elif self._was_speaking:
            # Classify completed lip-motion burst when speaker pauses
            word = self._classify_utterance(self._utterance_mar, self._utterance_width)
            if word != "None":
                self._last_word = word
                self._word_count += 1
            self._utterance_mar.clear()
            self._utterance_width.clear()
            self._was_speaking = False

        status = "Speaking (Lips Moving)" if is_speaking else "Silent (Lips Still)"
        return LipReadingResult(
            detected=True,
            is_speaking=is_speaking,
            status=status,
            viseme=viseme,
            lip_activity=activity,
            mouth_open_ratio=mar,
            mouth_width_ratio=width_ratio,
            experimental_word=self._last_word,
            lip_words_detected=self._word_count,
        )

    @staticmethod
    def _classify_utterance(mar_seq: Sequence[float], width_seq: Sequence[float]) -> str:
        """Heuristic trajectory classifier for 4 visually distinct lip commands."""
        if len(mar_seq) < 3 or len(width_seq) < 3:
            return "None"

        max_mar = max(mar_seq)
        min_mar = min(mar_seq)
        min_width = min(width_seq)
        max_width = max(width_seq)

        # Rounded lip narrowing -> "NO / OH"
        if min_width < 0.44 and max_mar >= 0.08:
            return "NO / OH"

        # Starts closed (bilabial M/B/P), opens, then returns near closed -> "BYE / STOP"
        if mar_seq[0] < 0.05 and max_mar >= 0.14 and mar_seq[-1] < 0.07:
            return "BYE / STOP"

        # Wide open vowel burst with spread/normal width -> "HELLO"
        if max_mar >= 0.22 and max_width >= 0.48:
            return "HELLO"

        # Moderate opening with spread mouth -> "YES"
        if max_mar >= 0.10 and max_width >= 0.46 and (max_mar - min_mar) >= 0.04:
            return "YES"

        return "None"
