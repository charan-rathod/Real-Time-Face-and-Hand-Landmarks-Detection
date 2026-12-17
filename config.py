"""Centralized configuration for the Real-Time Face & Hand Landmarks Detection app."""

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class CameraConfig:
    """Webcam capture configuration."""

    camera_index: int = 0
    frame_width: int = 800
    frame_height: int = 600
    flip_horizontal: bool = True


@dataclass(frozen=True)
class DetectorConfig:
    """MediaPipe Holistic model configuration."""

    static_image_mode: bool = False
    model_complexity: int = 1
    smooth_landmarks: bool = True
    enable_segmentation: bool = False
    refine_face_landmarks: bool = True
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    ear_threshold: float = 0.21
    blink_window_seconds: float = 60.0


@dataclass(frozen=True)
class DrawingConfig:
    """Colors (BGR) and line thickness settings for OpenCV overlays."""

    face_landmark_color: tuple[int, int, int] = (80, 220, 120)
    face_connection_color: tuple[int, int, int] = (60, 160, 90)
    left_hand_landmark_color: tuple[int, int, int] = (255, 190, 60)
    left_hand_connection_color: tuple[int, int, int] = (220, 140, 30)
    right_hand_landmark_color: tuple[int, int, int] = (70, 140, 255)
    right_hand_connection_color: tuple[int, int, int] = (40, 100, 220)
    pose_landmark_color: tuple[int, int, int] = (220, 120, 255)
    pose_connection_color: tuple[int, int, int] = (180, 80, 210)

    face_thickness: int = 1
    face_circle_radius: int = 1
    hand_thickness: int = 2
    hand_circle_radius: int = 3
    pose_thickness: int = 2
    pose_circle_radius: int = 3

    hud_bg_color: tuple[int, int, int] = (18, 20, 26)
    hud_border_color: tuple[int, int, int] = (75, 85, 105)
    hud_text_color: tuple[int, int, int] = (240, 244, 248)
    hud_muted_color: tuple[int, int, int] = (165, 175, 190)
    status_active_color: tuple[int, int, int] = (80, 225, 130)
    status_inactive_color: tuple[int, int, int] = (95, 105, 180)
    fps_color: tuple[int, int, int] = (80, 235, 255)
    iris_color: tuple[int, int, int] = (0, 255, 255)
    emotion_color: tuple[int, int, int] = (120, 230, 255)
    warning_color: tuple[int, int, int] = (90, 165, 255)


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration."""

    window_title: str = "Real-Time Face, Hand & Pose Landmarks Detection"
    show_fps: bool = True
    fps_smoothing: float = 0.85
    draw_landmarks: bool = True
    detect_pose: bool = True
    output_dir: Path = BASE_DIR / "output"
    screenshots_dir: Path = BASE_DIR / "assets" / "screenshots"
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    drawing: DrawingConfig = field(default_factory=DrawingConfig)


DEFAULT_CONFIG = AppConfig()
