"""Visualization helpers for rendering MediaPipe landmarks and HUD status overlays."""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

from config import DrawingConfig
from detector import DetectionResult
from utils import LEFT_IRIS_CENTER_ID, RIGHT_IRIS_CENTER_ID, normalized_to_pixel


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
        """Draw detected face contours, iris centers, hand skeletons, and body pose."""
        if not draw_landmarks or result.raw_results is None:
            return frame

        raw = result.raw_results
        height, width = frame.shape[:2]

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

            # Highlight iris centers when refine_face_landmarks provides 478 points.
            face_pts = getattr(raw.face_landmarks, "landmark", ())
            if len(face_pts) >= 478:
                for iris_idx in (LEFT_IRIS_CENTER_ID, RIGHT_IRIS_CENTER_ID):
                    px, py = normalized_to_pixel(
                        face_pts[iris_idx].x,
                        face_pts[iris_idx].y,
                        width,
                        height,
                    )
                    cv2.circle(frame, (px, py), 4, self.config.iris_color, -1, cv2.LINE_AA)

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
        """Render status card, facial ratios, eyes/blinks, gaze, emotion, and hand state."""
        height, width = frame.shape[:2]
        fa = result.face_analysis
        l_hand = result.left_hand_analysis
        r_hand = result.right_hand_analysis

        panel_x1, panel_y1 = 12, 12
        panel_x2, panel_y2 = min(445, width - 12), min(318, height - 48)
        self._draw_translucent_box(frame, panel_x1, panel_y1, panel_x2, panel_y2, alpha=0.72)

        font = cv2.FONT_HERSHEY_SIMPLEX
        y = 36

        if show_fps:
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (24, y),
                font,
                0.68,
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
                0.56,
                self.config.hud_muted_color,
                1,
                cv2.LINE_AA,
            )

        mode_text = f"Draw:{'ON' if draw_landmarks else 'OFF'}  Pose:{'ON' if draw_pose else 'OFF'}"
        cv2.putText(
            frame,
            mode_text,
            (185, y),
            font,
            0.46,
            self.config.hud_muted_color,
            1,
            cv2.LINE_AA,
        )

        y += 26
        face_detail = (
            f"{fa.face_shape} | Ratio {fa.face_aspect_ratio:.2f} | Eye/Face {fa.eye_to_face_ratio:.2f}"
            if result.face_detected
            else "Not detected"
        )
        emotion_detail = (
            f"{fa.emotion}{' (Serious)' if fa.serious_look and fa.emotion != 'Serious Look' else ''}"
            if result.face_detected
            else "Waiting"
        )
        eye_detail = (
            f"EAR {fa.avg_ear:.2f} | L:{'Open' if fa.left_eye_open else 'Closed'} R:{'Open' if fa.right_eye_open else 'Closed'}"
            if result.face_detected
            else "Not detected"
        )
        blink_detail = (
            f"{fa.blink_count} blinks | {fa.blink_rate_per_min:.1f}/min | Gaze: {fa.gaze_direction}"
            if result.face_detected
            else f"{fa.blink_count} blinks | {fa.blink_rate_per_min:.1f}/min"
        )

        status_rows = [
            ("Face", result.face_detected, face_detail),
            ("Emotion", result.face_detected, emotion_detail),
            ("Eyes", result.face_detected and not fa.is_blinking, eye_detail),
            ("Blink/Gaze", result.face_detected, blink_detail),
            (
                "Left Hand",
                result.left_hand_detected,
                l_hand.hand_state if result.left_hand_detected else "Not detected",
            ),
            (
                "Right Hand",
                result.right_hand_detected,
                r_hand.hand_state if result.right_hand_detected else "Not detected",
            ),
            (
                "Pose",
                result.pose_detected,
                f"{len(result.pose_landmarks)} pts"
                if result.pose_detected
                else ("Disabled" if not draw_pose else "Not detected"),
            ),
        ]

        for label, is_active, detail in status_rows:
            if y > panel_y2 - 10:
                break
            color = self.config.status_active_color if is_active else self.config.status_inactive_color
            cv2.circle(frame, (26, y - 4), 4, color, -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"{label}: {detail}",
                (38, y),
                font,
                0.45,
                self.config.hud_text_color if is_active else self.config.hud_muted_color,
                1,
                cv2.LINE_AA,
            )
            y += 24

        # Top-right summary pill for emotion & hand state
        highlights: list[str] = []
        if result.face_detected:
            highlights.append(f"Mood: {fa.emotion}")
            if fa.is_blinking:
                highlights.append("BLINK")
        if result.left_hand_detected:
            highlights.append(f"L: {l_hand.gesture}")
        if result.right_hand_detected:
            highlights.append(f"R: {r_hand.gesture}")

        if highlights and width >= 620:
            pill_text = "  |  ".join(highlights)
            (tw, _), _ = cv2.getTextSize(pill_text, font, 0.5, 2)
            gx2 = width - 12
            gx1 = max(panel_x2 + 12, gx2 - tw - 24)
            if gx2 - gx1 > 80:
                self._draw_translucent_box(frame, gx1, 12, gx2, 50, alpha=0.72)
                cv2.putText(
                    frame,
                    pill_text,
                    (gx1 + 12, 36),
                    font,
                    0.5,
                    self.config.emotion_color,
                    2,
                    cv2.LINE_AA,
                )

        if status_message:
            self._draw_translucent_box(
                frame,
                12,
                height - 80,
                min(width - 12, 620),
                height - 46,
                alpha=0.75,
            )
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

        self._draw_translucent_box(frame, 0, height - 34, width, height, alpha=0.72, border=False)
        shortcuts = "Q: Quit  |  S: Screenshot  |  D: Landmarks  |  F: FPS  |  P: Pose"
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
