"""Centralized configuration for the AI Human Interaction System."""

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
    """MediaPipe Holistic and analysis thresholds."""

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
class MouseConfig:
    """Virtual mouse cursor, click, and scroll settings."""

    enabled_by_default: bool = False
    smoothing: float = 0.35
    frame_margin: float = 0.15
    pinch_threshold: float = 0.35
    click_cooldown_seconds: float = 0.45
    scroll_cooldown_seconds: float = 0.18
    scroll_step: int = 120
    scroll_deadzone_y: float = 0.04


@dataclass(frozen=True)
class DrowsinessConfig:
    """Eye closure and yawning monitoring thresholds."""

    ear_threshold: float = 0.21
    eye_closed_alert_seconds: float = 1.2
    yawn_mar_threshold: float = 0.50
    yawn_min_duration_seconds: float = 0.45
    yawn_alert_count: int = 2


@dataclass(frozen=True)
class PostureConfig:
    """Body posture and squat exercise detection thresholds."""

    min_visibility: float = 0.40
    squat_down_angle: float = 115.0
    squat_up_angle: float = 155.0
    sitting_angle_max: float = 135.0


@dataclass(frozen=True)
class SignLanguageConfig:
    """Temporal smoothing for limited-vocabulary hand sign recognition."""

    stability_frames: int = 3


@dataclass(frozen=True)
class ExpressionModelConfig:
    """Configuration for the scikit-learn ML facial expression classifier."""

    model_path: Path = BASE_DIR / "models" / "expression_mlp.joblib"


@dataclass(frozen=True)
class SpeechConfig:
    """Microphone speech recognition, VAD energy gate, and transcript storage settings."""

    enabled_by_default: bool = True
    sample_rate: int = 16000
    chunk_seconds: float = 3.5
    energy_threshold: float = 0.012
    language: str = "en-US"
    transcript_json: Path = BASE_DIR / "output" / "speech_transcript.json"
    transcript_txt: Path = BASE_DIR / "output" / "speech_transcript.txt"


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
    alert_color: tuple[int, int, int] = (70, 70, 255)


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration."""

    window_title: str = "AI Human Interaction System"
    show_fps: bool = True
    fps_smoothing: float = 0.85
    draw_landmarks: bool = True
    detect_pose: bool = True
    output_dir: Path = BASE_DIR / "output"
    screenshots_dir: Path = BASE_DIR / "assets" / "screenshots"
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    mouse: MouseConfig = field(default_factory=MouseConfig)
    drowsiness: DrowsinessConfig = field(default_factory=DrowsinessConfig)
    posture: PostureConfig = field(default_factory=PostureConfig)
    sign_language: SignLanguageConfig = field(default_factory=SignLanguageConfig)
    expression_model: ExpressionModelConfig = field(default_factory=ExpressionModelConfig)
    speech: SpeechConfig = field(default_factory=SpeechConfig)
    drawing: DrawingConfig = field(default_factory=DrawingConfig)


DEFAULT_CONFIG = AppConfig()
