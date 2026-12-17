"""Visualization helpers for rendering MediaPipe landmarks and HUD status overlays."""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

from config import DrawingConfig
from detector import DetectionResult


class LandmarkDrawer:
    """Draws face, hand, and pose landmarks plus a clean real-time HUD overlay."""

    def __init__(self, config: DrawingConfig | None = None) -> None:
        self.config = config or DrawingConfig()
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_holistic = mp.solutions.holistic

    def draw_landmarks(
        self,
        frame: np.ndarray,
        result: DetectionResult,
        draw_landmarks: bool = True,
        draw_pose: bool = True,
    ) -> np.ndarray:
        """Draw detected face contours, hand skeletons, and body pose connections."""
        if not draw_landmarks or result.raw_results is None:
            return frame

        raw = result.raw_results

        if raw.face_landmarks is not None:
            self._mp_drawing.draw_landmarks(
                frame,
                raw.face_landmarks,
                self._mp_holistic.FACEMESH_CONTOURS,
                self._mp_drawing.DrawingSpec(
                    color=self.config.face_landmark_color,
                    thickness=self.config.face_thickness,
                    circle_radius=self.config.face_circle_radius,
                ),
                self._mp_drawing.DrawingSpec(
                    color=self.config.face_connection_color,
                    thickness=self.config.face_thickness,
                    circle_radius=self.config.face_circle_radius,
                ),
            )

        if raw.left_hand_landmarks is not None:
            self._mp_drawing.draw_landmarks(
                frame,
                raw.left_hand_landmarks,
                self._mp_holistic.HAND_CONNECTIONS,
                self._mp_drawing.DrawingSpec(
                    color=self.config.left_hand_landmark_color,
                    thickness=self.config.hand_thickness,
                    circle_radius=self.config.hand_circle_radius,
                ),
                self._mp_drawing.DrawingSpec(
                    color=self.config.left_hand_connection_color,
                    thickness=self.config.hand_thickness,
                    circle_radius=self.config.hand_circle_radius,
                ),
            )

        if raw.right_hand_landmarks is not None:
            self._mp_drawing.draw_landmarks(
                frame,
                raw.right_hand_landmarks,
                self._mp_holistic.HAND_CONNECTIONS,
                self._mp_drawing.DrawingSpec(
                    color=self.config.right_hand_landmark_color,
                    thickness=self.config.hand_thickness,
                    circle_radius=self.config.hand_circle_radius,
                ),
                self._mp_drawing.DrawingSpec(
                    color=self.config.right_hand_connection_color,
                    thickness=self.config.hand_thickness,
                    circle_radius=self.config.hand_circle_radius,
                ),
            )

        if draw_pose and raw.pose_landmarks is not None:
            self._mp_drawing.draw_landmarks(
                frame,
                raw.pose_landmarks,
                self._mp_holistic.POSE_CONNECTIONS,
                self._mp_drawing.DrawingSpec(
                    color=self.config.pose_landmark_color,
                    thickness=self.config.pose_thickness,
                    circle_radius=self.config.pose_circle_radius,
                ),
                self._mp_drawing.DrawingSpec(
                    color=self.config.pose_connection_color,
                    thickness=self.config.pose_thickness,
                    circle_radius=self.config.pose_circle_radius,
                ),
            )

        return frame

    def draw_hud(
        self,
        frame: np.ndarray,
        result: DetectionResult,
        fps: float = 0.0,
        show_fps: bool = True,
        draw_landmarks: bool = True,
        draw_pose: bool = True,
        status_message: str | None = None,
    ) -> np.ndarray:
        """Render status panel, FPS counter, recognized gestures, and shortcut bar."""
        height, width = frame.shape[:2]

        # Top-left status card (semi-transparent dark panel)
        panel_x1, panel_y1 = 12, 12
        panel_x2, panel_y2 = min(350, width - 12), 204
        self._draw_translucent_box(frame, panel_x1, panel_y1, panel_x2, panel_y2, alpha=0.68)

        font = cv2.FONT_HERSHEY_SIMPLEX
        y = 36

        if show_fps:
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (24, y),
                font,
                0.7,
                self.config.fps_color,
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                "FPS: HIDDEN",
                (24, y),
                font,
                0.6,
                self.config.hud_muted_color,
                1,
                cv2.LINE_AA,
            )

        mode_text = f"Draw:{'ON' if draw_landmarks else 'OFF'}  Pose:{'ON' if draw_pose else 'OFF'}"
        cv2.putText(
            frame,
            mode_text,
            (165, y),
            font,
            0.46,
            self.config.hud_muted_color,
            1,
            cv2.LINE_AA,
        )

        y += 28
        status_rows = [
            ("Face", result.face_detected, f"{len(result.face_landmarks)} pts" if result.face_detected else "Not detected"),
            (
                "Left Hand",
                result.left_hand_detected,
                f"{result.left_finger_count} | {result.left_gesture}" if result.left_hand_detected else "Not detected",
            ),
            (
                "Right Hand",
                result.right_hand_detected,
                f"{result.right_finger_count} | {result.right_gesture}" if result.right_hand_detected else "Not detected",
            ),
            (
                "Pose",
                result.pose_detected,
                f"{len(result.pose_landmarks)} pts" if result.pose_detected else ("Disabled" if not draw_pose else "Not detected"),
            ),
        ]

        for label, is_active, detail in status_rows:
            color = self.config.status_active_color if is_active else self.config.status_inactive_color
            cv2.circle(frame, (28, y - 5), 5, color, -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"{label}: {detail}",
                (42, y),
                font,
                0.5,
                self.config.hud_text_color if is_active else self.config.hud_muted_color,
                1,
                cv2.LINE_AA,
            )
            y += 27

        # Gesture highlight pill at top-right if either hand shows a recognized gesture
        active_gestures = []
        if result.left_hand_detected:
            active_gestures.append(f"L: {result.left_gesture} ({result.left_finger_count})")
        if result.right_hand_detected:
            active_gestures.append(f"R: {result.right_gesture} ({result.right_finger_count})")

        if active_gestures and width >= 540:
            gesture_text = "  |  ".join(active_gestures)
            (tw, _), _ = cv2.getTextSize(gesture_text, font, 0.55, 2)
            gx2 = width - 12
            gx1 = max(panel_x2 + 12, gx2 - tw - 24)
            self._draw_translucent_box(frame, gx1, 12, gx2, 52, alpha=0.68)
            cv2.putText(
                frame,
                gesture_text,
                (gx1 + 12, 38),
                font,
                0.55,
                self.config.fps_color,
                2,
                cv2.LINE_AA,
            )

        # Optional screenshot confirmation toast
        if status_message:
            self._draw_translucent_box(frame, 12, height - 80, min(width - 12, 620), height - 46, alpha=0.75)
            cv2.putText(
                frame,
                status_message,
                (22, height - 57),
                font,
                0.5,
                self.config.status_active_color,
                1,
                cv2.LINE_AA,
            )

        # Bottom keyboard shortcut bar
        self._draw_translucent_box(frame, 0, height - 34, width, height, alpha=0.72, border=False)
        shortcuts = "Q: Quit   |   S: Save Screenshot   |   D: Toggle Landmarks   |   F: Toggle FPS   |   P: Toggle Pose"
        cv2.putText(
            frame,
            shortcuts,
            (14, height - 12),
            font,
            0.46,
            self.config.hud_text_color,
            1,
            cv2.LINE_AA,
        )

        return frame

    def _draw_translucent_box(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        alpha: float = 0.65,
        border: bool = True,
    ) -> None:
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return

        roi = frame[y1:y2, x1:x2]
        overlay = np.full_like(roi, self.config.hud_bg_color)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)
        if border:
            cv2.rectangle(frame, (x1, y1), (x2, y2), self.config.hud_border_color, 1)
