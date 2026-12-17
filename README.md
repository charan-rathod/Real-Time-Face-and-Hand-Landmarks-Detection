# AI Human Interaction System — Real-Time Face, Hand & Pose Landmarks Detection

A modular, real-time Computer Vision and Human-Computer Interaction system built with **Python**, **OpenCV**, **MediaPipe Holistic**, **NumPy**, and **scikit-learn**. It detects 478 face+iris landmarks, 21 landmarks per hand, and 33 body pose landmarks to power **Gesture Recognition**, **Virtual Mouse Control**, **Drowsiness Detection**, **ML Facial Expression Classification**, **Limited-Vocabulary Sign Language Recognition**, **Body Posture & Squat Counting**, and a **Session Analytics Dashboard**.

> **Live Browser App & Analytics Dashboard:** [https://face-hand-landmarks.vercel.app](https://face-hand-landmarks.vercel.app)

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
| ML Classifier | `scikit-learn` (`MLPClassifier` + `StandardScaler`) | 6-class facial expression prediction |
| Testing | `pytest` | Automated unit and integration tests |
| Live Web Dashboard | MediaPipe Holistic JS + MLP JSON (`web/`) | Browser-based live app & analytics hosted on Vercel |

## 5. Features (8 Core System Modules)

1. **Real-Time Face & Hand Detection:** 468/478 face+iris landmarks, 21 landmarks per hand, 33 body pose landmarks, and smoothed FPS counter.
2. **Hand Gesture Recognition & Finger Breakdown:** Finger counting, open-finger listing, thumb–index pinch/hold detection, and custom gestures (**Open Palm**, **Closed Fist**, **Peace Sign**, **Thumbs Up**).
3. **Virtual Mouse Control (`virtual_mouse.py`):** Toggleable (`M` key) smoothed OS cursor movement (Index up), Left Click (Thumb+Index pinch), Right Click (Thumb+Middle pinch), and Vertical Scroll (Peace Sign).
4. **Drowsiness Detection (`drowsiness.py`):** Tracks 6-point Eye Aspect Ratio (`EAR`), continuous eye-closure duration, blink rate (`/min`), and Mouth Aspect Ratio (`MAR`) yawning alerts.
5. **ML Facial Expression Classification (`expression_model.py`):** `scikit-learn` `StandardScaler + MLPClassifier` trained on 7 normalized FaceMesh features predicting **Laughing**, **Happy / Smiling**, **Sad**, **Serious Look**, **Surprised**, and **Neutral**.
6. **Sign Language Recognition (`sign_language.py`):** Temporal-smoothed recognizer for a 10-sign static vocabulary (`HELLO`, `YES`, `PEACE / V`, `GOOD`, `ONE / POINT`, `THREE`, `FOUR`, `OK`, `I LOVE YOU`, `CALL ME`).
7. **Body Posture & Exercise Detection (`posture.py`):** Knee-angle calculation for **Standing / Sitting / Squatting** classification and automatic **Squat Rep Counting**.
8. **Analytics Dashboard (`analytics.py` & `web/`):** Records session telemetry, exports `session_summary.json`, `session_timeline.csv`, and an interactive `analytics_dashboard.html` report (`E` key or auto-saved on quit), plus a real-time browser dashboard on Vercel.
9. **Speech Recognition, Grammar Correction & Transcript Storage (`speech_assistant.py`):** Continuous VAD-endpointed speech capture with a 0.5s pre-roll buffer, adaptive noise floor, and audio normalization (`sounddevice` + `SpeechRecognition`, or in-browser `Whisper Base / Tiny` fallback on Web), cleans fillers/stutters, fixes grammar/agreement/articles/punctuation, and stores transcripts in `output/speech_transcript.json` and `output/speech_transcript.txt`.
10. **Visual Lip-Movement Analysis (`lip_reader.py`):** Uses MediaPipe FaceMesh lip landmarks for real-time **Visual VAD** (`Speaking` vs. `Silent`), live **Viseme** classification (`Closed`, `Rounded`, `Wide Open`, `Spread`), and an experimental 4-word lip-command detector (`HELLO`, `YES`, `NO / OH`, `BYE / STOP`). *(Open-vocabulary lip reading from landmarks alone without audio is not supported.)*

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
| `Q` | Quit the application, export analytics, and release camera |
| `S` | Save the current processed frame as a PNG in `output/` |
| `D` | Toggle landmark and skeleton drawing (`ON` / `OFF`) |
| `F` | Toggle the real-time FPS display (`ON` / `OFF`) |
| `P` | Toggle body pose & squat detection (`ON` / `OFF`) |
| `M` | Toggle Virtual Mouse Control (`ON` / `OFF`, starts `OFF` for safety) |
| `V` | Toggle Speech Recognition & Grammar Correction (`ON` / `OFF`) |
| `E` | Export `analytics_dashboard.html`, `session_summary.json`, and `session_timeline.csv` to `output/` |
| `R` | Reset session counters and speech transcript |

## 9. Running Automated Tests

```powershell
python -m pytest -v
```

**Observed test run (`.venv`, Python 3.12.7, Windows 11):** `30 passed` across `tests/test_detector.py` (5 tests), `tests/test_utils.py` (14 tests), `tests/test_interaction_modules.py` (6 tests), `tests/test_speech_assistant.py` (3 tests), and `tests/test_lip_reader.py` (2 tests).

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
