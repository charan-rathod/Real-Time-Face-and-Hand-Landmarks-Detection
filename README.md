# Real-Time Face, Hand & Pose Landmarks Detection

A modular, real-time Computer Vision application built with **Python**, **OpenCV**, **MediaPipe Holistic**, and **NumPy** to detect and visualize human facial contours, left/right hand skeletons (with fingertip extraction, finger counting, and geometric gesture recognition), full-body pose landmarks, and live FPS on Windows.

> **Live Browser Demo:** [https://face-hand-landmarks.vercel.app](https://face-hand-landmarks.vercel.app)

---

## 1. Project Overview

Human-computer interaction, touchless controls, and fitness/gesture analytics rely on accurate real-time tracking of faces, hands, and body posture from standard webcams. This project wraps **MediaPipe Holistic** in a clean, modular Python architecture that captures live frames via **OpenCV**, processes 3D normalized landmarks across four anatomical regions simultaneously, computes geometric hand gestures, and renders a non-blocking status HUD overlay.

## 2. Problem Statement

Using a single webcam feed to simultaneously track facial expressions, left and right hand articulations, and upper/full-body posture typically requires chaining separate detection pipelines, leading to high latency and duplicated image conversions. Additionally, tutorial scripts often mix camera initialization, inference, drawing, and UI overlays in a single monolithic file without error handling, FPS safety checks, or automated tests.

## 3. Project Objectives

- Open and configure a Windows webcam cleanly with graceful error handling and guaranteed resource cleanup.
- Detect **468 facial landmarks**, **21 left-hand landmarks**, **21 right-hand landmarks**, and **33 body pose landmarks** in a single pass using MediaPipe Holistic.
- Calculate smoothed real-time **FPS** safely without division-by-zero errors.
- Extract normalized `(x, y, z)` and pixel coordinates, including all 5 fingertips per hand.
- Count open fingers and classify basic static gestures (**Open Palm**, **Closed Fist**, **Peace Sign**, **Thumbs Up**) using geometric landmark rules.
- Provide interactive keyboard controls (`Q`, `S`, `D`, `F`, `P`) and timestamped screenshot saving.
- Validate core logic with `pytest` and provide clear Windows setup documentation.

## 4. Technologies Used

| Component | Technology | Purpose |
|---|---|---|
| Language | Python 3.12 (compatible with 3.11+) | Core runtime |
| Computer Vision | OpenCV (`opencv-python`) | Webcam capture, BGR/RGB conversion, HUD rendering, screenshots |
| ML Pipeline | MediaPipe (`mediapipe==0.10.21`) | Holistic face, hand, and pose landmark inference + drawing utilities |
| Numerics | NumPy (`numpy<2.0`) | Array validation and overlay blending |
| Testing | `pytest` | Automated unit and detector validation tests |
| Live Web Preview | MediaPipe Holistic JS (`web/`) | Browser-based webcam preview hosted on Vercel |

## 5. Features

- **Configurable Webcam Stream (`camera.py`):** Supports custom camera index, resolution (`800x600` default), mirror toggle, Windows DirectShow (`CAP_DSHOW`) initialization, and guaranteed `.release()`.
- **Face Landmark Detection:** Detects 468 face landmarks and draws `FACEMESH_CONTOURS` with live detection status.
- **Dual-Hand Detection, Fingertips & Hand State:** Tracks left and right hands (21 landmarks each), extracts normalized `(x, y, z)` and pixel coordinates, isolates fingertips (`4, 8, 12, 16, 20`), lists which fingers are open, and detects thumb-index pinch/holding state.
- **Face Structure & Proportions:** Computes face width, face height, aspect ratio, jaw-to-cheekbone ratio, eye-to-face ratio, mouth-to-face ratio, and coarse face shape (`Oval`, `Round`, `Oblong / Long`, `Square`).
- **Eye Detection, Blinking & Blink Rate:** Computes 6-point Eye Aspect Ratio (`EAR`) for left and right eyes, tracks open/closed eye state, counts blinks, and calculates sliding-window blinks per minute (`/min`).
- **Eye Turning / Gaze Direction:** Uses refined iris landmarks (`468`, `473` via `refine_face_landmarks=True`) to estimate gaze direction (`Center`, `Looking Left`, `Looking Right`, `Looking Up`, `Looking Down`).
- **Facial Emotion & Serious Look Heuristics:** Uses Mouth Aspect Ratio (`MAR`), mouth corner lift, eyebrow height, and brow furrow to classify `Laughing`, `Happy / Smiling`, `Sad`, `Serious Look`, `Surprised`, and `Neutral`.
- **Body Pose Detection:** Tracks 33 pose landmarks and renders `POSE_CONNECTIONS` (toggleable at runtime).
- **Safe Real-Time FPS Counter:** Exponentially smoothed FPS calculation guarded against zero/negative frame deltas.
- **Finger Counting & Gesture Recognition:** Geometric open/closed classification per finger and recognition of **Open Palm**, **Closed Fist**, **Peace Sign**, and **Thumbs Up**.
- **Interactive HUD & Keyboard Shortcuts:** Semi-transparent status panel, active gesture pill, screenshot toast, and runtime toggles.

## 6. System Architecture

```text
Webcam (Hardware / DirectShow)
   │
   ▼
OpenCV (camera.py: capture BGR frame, mirror flip, validate array)
   │
   ▼
BGR → RGB Conversion (detector.py: cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
   │
   ▼
MediaPipe Holistic (468 Face + 21 Left Hand + 21 Right Hand + 33 Pose)
   │
   ▼
Landmark Extraction & Geometry (utils.py: normalized→pixel, fingertips, finger count, gestures)
   │
   ▼
Drawing Utilities & HUD (drawing.py: contours, skeletons, FPS, status badges, shortcuts)
   │
   ▼
Real-Time Display & Controls (main.py: cv2.imshow, Q/S/D/F/P keys, PNG export to output/)
```

### Project Structure

```text
face_detection/
├── main.py                  # CLI arguments, application loop, keyboard controls
├── config.py                # Centralized camera, detector, drawing, and app settings
├── camera.py                # WebcamStream & CameraError handling
├── detector.py              # HolisticDetector & DetectionResult dataclass
├── drawing.py               # LandmarkDrawer & translucent HUD renderer
├── utils.py                 # Safe FPS, coordinate conversion, finger counting, gestures
├── requirements.txt         # Pinned compatible dependencies
├── README.md                # Documentation
├── .gitignore               # Ignores .venv, __pycache__, temporary captures
├── assets/
│   └── screenshots/         # Sample screenshots
├── output/                  # Saved runtime captures (S key)
├── tests/
│   ├── test_detector.py     # Detector, drawer, camera error, and CLI tests
│   └── test_utils.py        # FPS, coordinates, fingertips, counting, gesture tests
└── web/                     # Browser live preview (MediaPipe Holistic JS + Vercel config)
    ├── index.html
    └── vercel.json
```

## 7. Installation Instructions (Windows)

### Prerequisites
- **Python 3.11 or 3.12** (MediaPipe `solutions.holistic` requires Python <= 3.12; Python 3.13 is not supported by `mediapipe==0.10.21`)
- A working webcam (for live capture)

### Virtual Environment Setup & Dependency Installation

Open **PowerShell** in the project folder:

```powershell
# 1. Create a virtual environment using Python 3.11 or 3.12
py -3.12 -m venv .venv

# 2. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 8. How to Run the Application

```powershell
# Run with default settings (camera 0, 800x600, mirrored)
python main.py

# Optional flags:
python main.py --camera 1 --width 1280 --height 720 --no-flip
```

### Keyboard Shortcuts

| Key | Action |
|---|---|
| `Q` | Quit the application and release camera resources |
| `S` | Save the current processed frame as a timestamped PNG in `output/` |
| `D` | Toggle landmark and skeleton drawing (`ON` / `OFF`) |
| `F` | Toggle the real-time FPS display (`ON` / `OFF`) |
| `P` | Toggle body pose detection and rendering (`ON` / `OFF`) |

## 9. Running Automated Tests

```powershell
python -m pytest -v
```

**Observed test run (`.venv`, Python 3.12.7, Windows 11):** `19 passed` across `tests/test_detector.py` (5 tests) and `tests/test_utils.py` (14 tests).

## 10. Core Computer Vision Concepts Explained

- **MediaPipe Holistic:** A unified multi-stage pipeline that combines pose estimation, face mesh, and hand landmark models in a single synchronized graph, sharing region-of-interest crops so face and hands are tracked accurately relative to the body.
- **Face Landmarks (468 points):** 3D mesh vertices across eyebrows, eyes, nose, lips, and face oval. `FACEMESH_CONTOURS` draws clean outlines without cluttering the image.
- **Hand Landmarks (21 points per hand):** Covers the wrist (`0`), thumb (`1–4`), index (`5–8`), middle (`9–12`), ring (`13–16`), and pinky (`17–20`). Fingertips are indices `4, 8, 12, 16, 20`.
- **Pose Landmarks (33 points):** Full-body skeletal keypoints including nose, shoulders, elbows, wrists, hips, knees, and ankles.
- **Normalized Coordinates:** MediaPipe returns `x` and `y` in `[0.0, 1.0]` relative to frame width and height, plus relative depth `z`. `normalized_to_pixel()` multiplies and clamps these values to pixel indices.
- **BGR vs. RGB Conversion:** OpenCV captures and renders images in **BGR** channel order, whereas MediaPipe models are trained on **RGB** images. Converting via `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` ensures accurate colors and detection confidence.
- **Detection vs. Tracking Confidence:** `min_detection_confidence` controls the threshold to initially locate a face/hand/person, while `min_tracking_confidence` controls when existing landmarks can be tracked across frames without re-running full detection.
- **FPS Calculation:** Instantaneous FPS is `1 / (t_now - t_prev)`. Exponential smoothing stabilizes display jitter, and non-positive time deltas (`dt <= 0`) are guarded to avoid division by zero.

## 11. Project Screenshots

- Runtime screenshots captured via the `S` key are saved automatically to `output/capture_YYYYMMDD_HHMMSS_mmm.png`.
- Store curated documentation screenshots in `assets/screenshots/`.

## 12. Applications and Use Cases

- Touchless media and presentation controls
- Gesture-driven accessibility interfaces
- Ergonomics, posture, and fitness form tracking
- Computer vision prototyping and educational demos

## 13. Limitations

- **Geometric gesture rules only:** Finger counting and gesture recognition use 2D landmark geometry rather than a trained temporal/ML classifier. Extreme hand rotation, occlusion, or edge-of-frame cropping can cause miscounts.
- **Not a sign-language translator:** Only four static gestures (**Open Palm**, **Closed Fist**, **Peace Sign**, **Thumbs Up**) plus finger counts are supported; trained sign-language recognition is out of scope.
- **Python version constraint:** `mediapipe==0.10.21` (`mp.solutions.holistic`) targets Python 3.9–3.12 on Windows x64.
- **Lighting & motion blur:** Low light or rapid movement reduces MediaPipe tracking confidence.

## 14. Future Enhancements

- Add temporal smoothing and a trained classifier (e.g., MLP/LSTM on normalized landmark vectors) for dynamic gestures and sign-language vocabulary.
- Export structured landmark telemetry to CSV/JSON for offline biomechanics analysis.
- Add multi-person tracking support via MediaPipe Tasks API.

## 15. Author and Contributions

Developed by **Banothu Charan** ([charan-rathod](https://github.com/charan-rathod)). Contributions, issues, and pull requests are welcome.
