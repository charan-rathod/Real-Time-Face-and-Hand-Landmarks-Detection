"""Visualization helpers for rendering MediaPipe landmarks and HUD status overlays."""

from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np

from config import DrawingConfig
from detector import DetectionResult
from speech_assistant import SpeechStatus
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

        # Draw virtual pointer reticle when virtual mouse is active
        ma = result.mouse_action
        if ma.enabled and ma.active:
            px, py = normalized_to_pixel(ma.norm_x, ma.norm_y, width, height)
            color = self.config.status_active_color if "Click" in ma.action else self.config.fps_color
            cv2.circle(frame, (px, py), 10, color, 2, cv2.LINE_AA)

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
        speech_status: SpeechStatus | None = None,
    ) -> np.ndarray:
        """Render status card covering all 8 AI Human Interaction System modules."""
        height, width = frame.shape[:2]
        fa = result.face_analysis
        expr = result.expression
        dr = result.drowsiness
        l_hand = result.left_hand_analysis
        r_hand = result.right_hand_analysis
        pr = result.posture
        ma = result.mouse_action

        panel_x1, panel_y1 = 12, 12
        panel_x2, panel_y2 = min(495, width - 12), min(392, height - 96)
        self._draw_translucent_box(frame, panel_x1, panel_y1, panel_x2, panel_y2, alpha=0.74)

        font = cv2.FONT_HERSHEY_SIMPLEX
        y = 35

        if show_fps:
            cv2.putText(frame, f"FPS: {fps:.1f}", (24, y), font, 0.65, self.config.fps_color, 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, "FPS: HIDDEN", (24, y), font, 0.55, self.config.hud_muted_color, 1, cv2.LINE_AA)

        mode_text = (
            f"Draw:{'ON' if draw_landmarks else 'OFF'}  "
            f"Pose:{'ON' if draw_pose else 'OFF'}  "
            f"Mouse:{'ON' if ma.enabled else 'OFF'}"
        )
        cv2.putText(frame, mode_text, (165, y), font, 0.43, self.config.hud_muted_color, 1, cv2.LINE_AA)

        y += 24
        face_detail = (
            f"{fa.face_shape} | Ratio {fa.face_aspect_ratio:.2f}"
            if result.face_detected
            else "Not detected"
        )
        expr_detail = (
            f"{expr.label} ({expr.confidence * 100:.0f}%)"
            if result.face_detected and expr.label != "Unknown"
            else "Waiting"
        )
        eye_detail = (
            f"EAR {fa.avg_ear:.2f} | Blinks {fa.blink_count} ({fa.blink_rate_per_min:.1f}/m) | {fa.gaze_direction}"
            if result.face_detected
            else f"Blinks {fa.blink_count} ({fa.blink_rate_per_min:.1f}/m)"
        )
        drowsy_detail = f"{dr.status} | Yawns: {dr.yawn_count}"
        left_detail = (
            f"{l_hand.hand_state} | Sign: {result.left_sign.sign}"
            if result.left_hand_detected
            else "Not detected"
        )
        right_detail = (
            f"{r_hand.hand_state} | Sign: {result.right_sign.sign}"
            if result.right_hand_detected
            else "Not detected"
        )
        pose_detail = (
            f"{pr.posture} ({pr.knee_angle:.0f} deg) | Squats: {pr.squat_count}"
            if pr.detected and pr.knee_angle > 0
            else (f"{pr.posture} | Squats: {pr.squat_count}" if draw_pose else f"Disabled | Squats: {pr.squat_count}")
        )

        lr = result.lip_reading
        lip_detail = (
            f"{lr.status} | {lr.viseme} | Word: {lr.experimental_word}"
            if lr.detected
            else "No Face"
        )

        status_rows = [
            ("Face", result.face_detected, face_detail, False),
            ("ML Expr", result.face_detected, expr_detail, False),
            ("Eyes/Gaze", result.face_detected and not fa.is_blinking, eye_detail, False),
            ("Drowsiness", result.face_detected and not dr.is_drowsy, drowsy_detail, dr.is_drowsy),
            ("Lip-Read", lr.is_speaking, lip_detail, False),
            ("Left Hand", result.left_hand_detected, left_detail, False),
            ("Right Hand", result.right_hand_detected, right_detail, False),
            ("Posture", pr.detected, pose_detail, False),
            ("V-Mouse", ma.enabled and ma.active, ma.action, False),
            (
                "Voice",
                speech_status.enabled and speech_status.listening if speech_status else False,
                f"{speech_status.status_label} | Saved: {speech_status.total_utterances}"
                if speech_status
                else "Off",
                False,
            ),
        ]

        for label, is_active, detail, is_alert in status_rows:
            if y > panel_y2 - 10:
                break
            if is_alert:
                color = self.config.alert_color
                text_color = self.config.alert_color
            else:
                color = self.config.status_active_color if is_active else self.config.status_inactive_color
                text_color = self.config.hud_text_color if is_active else self.config.hud_muted_color

            cv2.circle(frame, (26, y - 4), 4, color, -1, cv2.LINE_AA)
            cv2.putText(frame, f"{label}: {detail}", (38, y), font, 0.43, text_color, 1, cv2.LINE_AA)
            y += 23

        # Top-right highlight pill
        highlights: list[str] = []
        if dr.is_drowsy:
            highlights.append(dr.status)
        elif result.face_detected:
            highlights.append(f"ML: {expr.label}")
        if result.right_sign.detected and result.right_sign.sign != "Unknown":
            highlights.append(f"Sign: {result.right_sign.sign}")
        elif result.left_sign.detected and result.left_sign.sign != "Unknown":
            highlights.append(f"Sign: {result.left_sign.sign}")
        if pr.squat_count > 0:
            highlights.append(f"Squats: {pr.squat_count}")

        if highlights and width >= 640:
            pill_text = "  |  ".join(highlights)
            (tw, _), _ = cv2.getTextSize(pill_text, font, 0.48, 2)
            gx2 = width - 12
            gx1 = max(panel_x2 + 12, gx2 - tw - 24)
            if gx2 - gx1 > 80:
                self._draw_translucent_box(frame, gx1, 12, gx2, 48, alpha=0.74)
                pill_color = self.config.alert_color if dr.is_drowsy else self.config.emotion_color
                cv2.putText(frame, pill_text, (gx1 + 12, 35), font, 0.48, pill_color, 2, cv2.LINE_AA)

        if speech_status and speech_status.latest_corrected:
            caption_y1 = height - 98
            caption_y2 = height - 40
            self._draw_translucent_box(frame, 12, caption_y1, width - 12, caption_y2, alpha=0.78)
            raw_clip = speech_status.latest_raw[:72]
            corr_clip = speech_status.latest_corrected[:72]
            cv2.putText(frame, f"Spoken: {raw_clip}", (22, caption_y1 + 20), font, 0.43, self.config.hud_muted_color, 1, cv2.LINE_AA)
            cv2.putText(frame, f"Corrected: {corr_clip}", (22, caption_y1 + 43), font, 0.48, self.config.status_active_color, 1, cv2.LINE_AA)

        if status_message:
            toast_y2 = height - 104 if (speech_status and speech_status.latest_corrected) else height - 44
            toast_y1 = toast_y2 - 34
            self._draw_translucent_box(frame, 12, toast_y1, min(width - 12, 680), toast_y2, alpha=0.78)
            cv2.putText(frame, status_message, (22, toast_y2 - 11), font, 0.48, self.config.status_active_color, 1, cv2.LINE_AA)

        self._draw_translucent_box(frame, 0, height - 34, width, height, alpha=0.74, border=False)
        shortcuts = "Q:Quit  S:Shot  D:Draw  F:FPS  P:Pose  M:Mouse  V:Voice  E:Export  R:Reset"
        cv2.putText(frame, shortcuts, (14, height - 12), font, 0.43, self.config.hud_text_color, 1, cv2.LINE_AA)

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
