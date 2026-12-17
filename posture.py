"""Body posture classification (Standing / Sitting / Squatting) and squat rep counter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from config import PostureConfig
from utils import _get_landmark_sequence


@dataclass
class PostureResult:
    """Output of body posture and squat exercise analysis."""

    detected: bool = False
    posture: str = "Not Detected"
    knee_angle: float = 0.0
    squat_count: int = 0
    squat_stage: str = "UP"


def calculate_joint_angle(
    a: Any,
    b: Any,
    c: Any,
    aspect: float = 1.0,
) -> float:
    """Calculate the interior angle (degrees in [0, 180]) at vertex b from points a-b-c."""
    ax, ay = float(a.x) * aspect, float(a.y)
    bx, by = float(b.x) * aspect, float(b.y)
    cx, cy = float(c.x) * aspect, float(c.y)

    v1x, v1y = ax - bx, ay - by
    v2x, v2y = cx - bx, cy - by

    mag1 = math.hypot(v1x, v1y)
    mag2 = math.hypot(v2x, v2y)
    if mag1 <= 1e-6 or mag2 <= 1e-6:
        return 0.0

    cos_theta = (v1x * v2x + v1y * v2y) / (mag1 * mag2)
    cos_theta = min(max(cos_theta, -1.0), 1.0)
    return math.degrees(math.acos(cos_theta))


class PostureMonitor:
    """Tracks sitting vs. standing posture and counts squat repetitions from 33 pose landmarks."""

    def __init__(self, config: PostureConfig | None = None) -> None:
        self.config = config or PostureConfig()
        self._squat_count = 0
        self._squat_stage = "UP"

    @property
    def squat_count(self) -> int:
        return self._squat_count

    def reset(self) -> None:
        self._squat_count = 0
        self._squat_stage = "UP"

    def update(
        self,
        landmark_list: Any,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> PostureResult:
        """Analyze 33 MediaPipe Pose landmarks for posture and squat reps."""
        landmarks: Sequence[Any] = _get_landmark_sequence(landmark_list)
        if len(landmarks) < 29:
            return PostureResult(
                detected=False,
                posture="Not Detected",
                knee_angle=0.0,
                squat_count=self._squat_count,
                squat_stage=self._squat_stage,
            )

        aspect = (
            float(frame_width) / float(frame_height)
            if frame_width and frame_height and frame_height > 0
            else 1.0
        )

        # Evaluate whichever leg (left: 23-25-27, right: 24-26-28) has sufficient visibility
        angles: list[float] = []
        for hip_id, knee_id, ankle_id in ((23, 25, 27), (24, 26, 28)):
            vis = min(
                float(getattr(landmarks[hip_id], "visibility", 1.0)),
                float(getattr(landmarks[knee_id], "visibility", 1.0)),
                float(getattr(landmarks[ankle_id], "visibility", 1.0)),
            )
            if vis >= self.config.min_visibility:
                angles.append(
                    calculate_joint_angle(
                        landmarks[hip_id],
                        landmarks[knee_id],
                        landmarks[ankle_id],
                        aspect=aspect,
                    )
                )

        if not angles:
            # Upper body is visible, but legs/knees are out of frame
            return PostureResult(
                detected=True,
                posture="Upper Body Only",
                knee_angle=0.0,
                squat_count=self._squat_count,
                squat_stage=self._squat_stage,
            )

        avg_angle = sum(angles) / len(angles)

        # Squat rep state machine
        if avg_angle <= self.config.squat_down_angle:
            self._squat_stage = "DOWN"
        elif avg_angle >= self.config.squat_up_angle and self._squat_stage == "DOWN":
            self._squat_stage = "UP"
            self._squat_count += 1

        # Posture label
        if avg_angle <= self.config.squat_down_angle:
            posture = "Squatting"
        elif avg_angle <= self.config.sitting_angle_max:
            posture = "Sitting"
        else:
            posture = "Standing"

        return PostureResult(
            detected=True,
            posture=posture,
            knee_angle=avg_angle,
            squat_count=self._squat_count,
            squat_stage=self._squat_stage,
        )
