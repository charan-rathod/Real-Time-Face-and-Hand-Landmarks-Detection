"""Main entry point for the AI Human Interaction System."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from analytics import SessionAnalytics
from camera import CameraError, WebcamStream
from config import AppConfig, CameraConfig, DEFAULT_CONFIG, MouseConfig, SpeechConfig
from detector import HolisticDetector
from drawing import LandmarkDrawer
from speech_assistant import SpeechRecognizerWorker
from utils import FPSTracker, build_screenshot_path
from virtual_mouse import NullMouseBackend, Win32MouseBackend


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI overrides for camera, resolution, virtual mouse, and output folder."""
    parser = argparse.ArgumentParser(
        description="AI Human Interaction System using Python, MediaPipe Holistic, OpenCV, and scikit-learn."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=DEFAULT_CONFIG.camera.camera_index,
        help=f"Webcam device index (default: {DEFAULT_CONFIG.camera.camera_index}).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_CONFIG.camera.frame_width,
        help=f"Target capture width in pixels (default: {DEFAULT_CONFIG.camera.frame_width}).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_CONFIG.camera.frame_height,
        help=f"Target capture height in pixels (default: {DEFAULT_CONFIG.camera.frame_height}).",
    )
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Disable horizontal mirroring of the webcam feed.",
    )
    parser.add_argument(
        "--enable-mouse",
        action="store_true",
        help="Start with Virtual Mouse Control enabled (can always be toggled with M).",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=DEFAULT_CONFIG.output_dir,
        help=f"Directory where screenshots and analytics reports are saved (default: {DEFAULT_CONFIG.output_dir}).",
    )
    return parser.parse_args(argv)


def run_app(config: AppConfig) -> int:
    """Run the real-time AI Human Interaction loop and handle keyboard controls."""
    draw_landmarks = config.draw_landmarks
    show_fps = config.show_fps
    detect_pose = config.detect_pose

    status_message: str | None = None
    status_expires_at = 0.0

    fps_tracker = FPSTracker(smoothing=config.fps_smoothing)
    drawer = LandmarkDrawer(config.drawing)
    analytics = SessionAnalytics()
    speech_worker = SpeechRecognizerWorker(config=config.speech)
    mouse_backend = Win32MouseBackend() if sys.platform.startswith("win") else NullMouseBackend()

    try:
        speech_worker.start()
        cv2.namedWindow(config.window_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            config.window_title,
            config.camera.frame_width,
            config.camera.frame_height,
        )

        with WebcamStream(
            camera_index=config.camera.camera_index,
            width=config.camera.frame_width,
            height=config.camera.frame_height,
            flip_horizontal=config.camera.flip_horizontal,
        ) as stream, HolisticDetector(
            config=config.detector,
            drowsiness_config=config.drowsiness,
            posture_config=config.posture,
            sign_config=config.sign_language,
            mouse_config=config.mouse,
            expression_config=config.expression_model,
            mouse_backend=mouse_backend,
        ) as detector:
            while True:
                frame = stream.read()
                result = detector.process(frame, detect_pose=detect_pose)
                fps = fps_tracker.update()
                analytics.record(result, fps=fps)

                drawer.draw_landmarks(
                    frame,
                    result,
                    draw_landmarks=draw_landmarks,
                    draw_pose=detect_pose,
                )

                now = time.perf_counter()
                active_status = status_message if now < status_expires_at else None

                drawer.draw_hud(
                    frame,
                    result,
                    fps=fps,
                    show_fps=show_fps,
                    draw_landmarks=draw_landmarks,
                    draw_pose=detect_pose,
                    status_message=active_status,
                    speech_status=speech_worker.get_status(),
                )

                cv2.imshow(config.window_title, frame)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("d"), ord("D")):
                    draw_landmarks = not draw_landmarks
                    status_message = f"Landmark drawing: {'ON' if draw_landmarks else 'OFF'}"
                    status_expires_at = time.perf_counter() + 2.0
                elif key in (ord("f"), ord("F")):
                    show_fps = not show_fps
                    status_message = f"FPS overlay: {'ON' if show_fps else 'OFF'}"
                    status_expires_at = time.perf_counter() + 2.0
                elif key in (ord("p"), ord("P")):
                    detect_pose = not detect_pose
                    status_message = f"Pose & Squat detection: {'ON' if detect_pose else 'OFF'}"
                    status_expires_at = time.perf_counter() + 2.0
                elif key in (ord("m"), ord("M")):
                    enabled = detector.toggle_mouse()
                    status_message = f"Virtual Mouse Control: {'ON' if enabled else 'OFF'}"
                    status_expires_at = time.perf_counter() + 2.5
                elif key in (ord("v"), ord("V")):
                    voice_on = speech_worker.toggle()
                    status_message = f"Speech Recognition: {'ON' if voice_on else 'PAUSED'}"
                    status_expires_at = time.perf_counter() + 2.5
                elif key in (ord("r"), ord("R")):
                    detector.reset_session()
                    analytics.reset()
                    speech_worker.reset()
                    status_message = "Session counters & speech transcript reset"
                    status_expires_at = time.perf_counter() + 2.5
                elif key in (ord("e"), ord("E")):
                    analytics.set_speech_entries(speech_worker.storage.get_all())
                    exported = analytics.export(config.output_dir)
                    status_message = f"Analytics exported: {exported['html'].name}"
                    status_expires_at = time.perf_counter() + 3.0
                elif key in (ord("s"), ord("S")):
                    screenshot_path = build_screenshot_path(config.output_dir)
                    if cv2.imwrite(str(screenshot_path), frame):
                        status_message = f"Screenshot saved: {screenshot_path.name}"
                    else:
                        status_message = f"Failed to save screenshot to {screenshot_path}"
                    status_expires_at = time.perf_counter() + 3.0

                if cv2.getWindowProperty(config.window_title, cv2.WND_PROP_VISIBLE) < 1:
                    break

            # Export final session analytics automatically on exit if frames were captured
            if analytics.total_frames > 0:
                analytics.set_speech_entries(speech_worker.storage.get_all())
                exported = analytics.export(config.output_dir)
                print(f"[Analytics] Session dashboard saved to: {exported['html']}")
    except CameraError as exc:
        print(f"[Camera Error] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    except Exception as exc:  # pragma: no cover - runtime safety net
        print(f"[Application Error] {exc}", file=sys.stderr)
        return 1
    finally:
        speech_worker.stop()
        cv2.destroyAllWindows()

    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    config = AppConfig(
        output_dir=args.save_dir,
        camera=CameraConfig(
            camera_index=args.camera,
            frame_width=args.width,
            frame_height=args.height,
            flip_horizontal=not args.no_flip,
        ),
        mouse=MouseConfig(enabled_by_default=args.enable_mouse),
    )
    return run_app(config)


if __name__ == "__main__":
    raise SystemExit(main())
