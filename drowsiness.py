"""Drowsiness monitoring via sustained eye closure, blink rate, and yawning detection."""

from __future__ import annotations

import time
from dataclasses import dataclass

from config import DrowsinessConfig


@dataclass
class DrowsinessResult:
    """Per-frame drowsiness state and cumulative yawn/closure metrics."""

    status: str = "Alert"
    is_drowsy: bool = False
    is_yawning: bool = False
    eye_closed_duration: float = 0.0
    yawn_count: int = 0
    mouth_aspect_ratio: float = 0.0


class DrowsinessMonitor:
    """Monitors eye closure duration and mouth yawning to flag fatigue/drowsiness."""

    def __init__(self, config: DrowsinessConfig | None = None) -> None:
        self.config = config or DrowsinessConfig()
        self._eye_closed_since: float | None = None
        self._yawn_since: float | None = None
        self._yawn_counted_in_current_open = False
        self._yawn_count = 0

    @property
    def yawn_count(self) -> int:
        return self._yawn_count

    def reset(self) -> None:
        self._eye_closed_since = None
        self._yawn_since = None
        self._yawn_counted_in_current_open = False
        self._yawn_count = 0

    def update(
        self,
        avg_ear: float,
        mouth_aspect_ratio: float,
        face_detected: bool = True,
        current_time: float | None = None,
    ) -> DrowsinessResult:
        """Update drowsiness timers from EAR and MAR values."""
        now = time.perf_counter() if current_time is None else float(current_time)

        if not face_detected:
            self._eye_closed_since = None
            self._yawn_since = None
            self._yawn_counted_in_current_open = False
            return DrowsinessResult(
                status="No Face",
                is_drowsy=False,
                is_yawning=False,
                eye_closed_duration=0.0,
                yawn_count=self._yawn_count,
                mouth_aspect_ratio=0.0,
            )

        # Eye closure duration tracking
        eye_closed_duration = 0.0
        if 0.0 < avg_ear < self.config.ear_threshold:
            if self._eye_closed_since is None:
                self._eye_closed_since = now
            eye_closed_duration = max(0.0, now - self._eye_closed_since)
        else:
            self._eye_closed_since = None

        # Yawn detection tracking
        is_yawning = False
        if mouth_aspect_ratio >= self.config.yawn_mar_threshold:
            if self._yawn_since is None:
                self._yawn_since = now
            yawn_dur = now - self._yawn_since
            if yawn_dur >= self.config.yawn_min_duration_seconds:
                is_yawning = True
                if not self._yawn_counted_in_current_open:
                    self._yawn_count += 1
                    self._yawn_counted_in_current_open = True
        else:
            self._yawn_since = None
            self._yawn_counted_in_current_open = False

        eye_alert = eye_closed_duration >= self.config.eye_closed_alert_seconds
        yawn_alert = self._yawn_count >= self.config.yawn_alert_count and is_yawning
        is_drowsy = eye_alert or yawn_alert

        if eye_alert:
            status = "DROWSY ALERT (Eyes)"
        elif is_drowsy:
            status = "DROWSY ALERT (Yawns)"
        elif is_yawning:
            status = "Yawning"
        elif eye_closed_duration > 0.2:
            status = "Eyes Closing"
        else:
            status = "Alert"

        return DrowsinessResult(
            status=status,
            is_drowsy=is_drowsy,
            is_yawning=is_yawning,
            eye_closed_duration=eye_closed_duration,
            yawn_count=self._yawn_count,
            mouth_aspect_ratio=mouth_aspect_ratio,
        )
