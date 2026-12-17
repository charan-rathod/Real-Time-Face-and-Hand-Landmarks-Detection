"""Scikit-learn MLP classifier for facial expression classification from FaceMesh features."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils import (
    LEFT_EYE_EAR_IDS,
    RIGHT_EYE_EAR_IDS,
    _distance_2d,
    _get_landmark_sequence,
    compute_eye_aspect_ratio,
)

EXPRESSION_CLASSES: tuple[str, ...] = (
    "Laughing",
    "Happy / Smiling",
    "Sad",
    "Serious Look",
    "Surprised",
    "Neutral",
)

# Feature prototype means:
# [avg_ear, mar, mouth_width_ratio, smile_score, brow_height, inner_brow_gap, lip_pucker_ratio]
_CLASS_PROTOTYPES: dict[str, tuple[float, ...]] = {
    "Laughing":        (0.24, 0.36, 0.62,  0.045, 0.21, 0.26, 0.16),
    "Happy / Smiling": (0.26, 0.08, 0.59,  0.036, 0.22, 0.27, 0.10),
    "Sad":             (0.24, 0.06, 0.45, -0.055, 0.17, 0.22, 0.10),
    "Serious Look":    (0.23, 0.04, 0.47, -0.005, 0.14, 0.19, 0.08),
    "Surprised":       (0.35, 0.44, 0.48,  0.005, 0.30, 0.30, 0.20),
    "Neutral":         (0.26, 0.05, 0.50, -0.010, 0.21, 0.26, 0.10),
}
_FEATURE_STDS = np.array([0.025, 0.04, 0.03, 0.012, 0.018, 0.02, 0.02], dtype=np.float64)


@dataclass
class ExpressionPrediction:
    """Output from the ML facial expression classifier."""

    label: str = "Unknown"
    confidence: float = 0.0
    probabilities: dict[str, float] = field(default_factory=dict)
    model_name: str = "MLPClassifier (sklearn)"


def extract_expression_features(
    landmark_list: Any,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> np.ndarray | None:
    """Extract a 7-element scale- and aspect-normalized feature vector from 468+ face landmarks."""
    landmarks: Sequence[Any] = _get_landmark_sequence(landmark_list)
    if len(landmarks) < 468:
        return None

    aspect = (
        float(frame_width) / float(frame_height)
        if frame_width and frame_height and frame_height > 0
        else 1.0
    )

    inter_ocular = max(_distance_2d(landmarks[33], landmarks[263], aspect), 1e-6)
    mouth_width = max(_distance_2d(landmarks[61], landmarks[291], aspect), 1e-6)
    mouth_open = _distance_2d(landmarks[13], landmarks[14], aspect)

    l_ear = compute_eye_aspect_ratio(landmarks, LEFT_EYE_EAR_IDS, aspect=aspect)
    r_ear = compute_eye_aspect_ratio(landmarks, RIGHT_EYE_EAR_IDS, aspect=aspect)
    avg_ear = (l_ear + r_ear) / 2.0

    mar = mouth_open / mouth_width
    mouth_width_ratio = mouth_width / inter_ocular

    mouth_center_y = (float(landmarks[13].y) + float(landmarks[14].y)) / 2.0
    corners_avg_y = (float(landmarks[61].y) + float(landmarks[291].y)) / 2.0
    smile_score = (mouth_center_y - corners_avg_y) / inter_ocular

    left_brow = float(landmarks[159].y) - float(landmarks[105].y)
    right_brow = float(landmarks[386].y) - float(landmarks[334].y)
    brow_height = ((left_brow + right_brow) / 2.0) / inter_ocular
    inner_brow_gap = _distance_2d(landmarks[107], landmarks[336], aspect) / inter_ocular

    # Outer lip vertical span (0 = upper lip, 17 = lower lip) relative to inter-ocular
    outer_lip_height = _distance_2d(landmarks[0], landmarks[17], aspect) / inter_ocular

    return np.array(
        [
            avg_ear,
            mar,
            mouth_width_ratio,
            smile_score,
            brow_height,
            inner_brow_gap,
            outer_lip_height,
        ],
        dtype=np.float64,
    )


def build_calibration_dataset(
    samples_per_class: int = 120,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic calibration samples around anatomical FaceMesh prototypes."""
    rng = np.random.default_rng(seed)
    features: list[np.ndarray] = []
    labels: list[str] = []

    for label in EXPRESSION_CLASSES:
        proto = np.array(_CLASS_PROTOTYPES[label], dtype=np.float64)
        noise = rng.normal(loc=0.0, scale=_FEATURE_STDS, size=(samples_per_class, len(proto)))
        samples = proto + noise
        # Keep non-negative ratio features strictly >= 0.
        samples[:, [0, 1, 2, 4, 5, 6]] = np.clip(samples[:, [0, 1, 2, 4, 5, 6]], 0.0, 2.0)
        features.append(samples)
        labels.extend([label] * samples_per_class)

    return np.vstack(features), np.array(labels)


def train_expression_pipeline(samples_per_class: int = 120, seed: int = 42) -> Pipeline:
    """Train a StandardScaler + MLPClassifier pipeline for expression classification."""
    X, y = build_calibration_dataset(samples_per_class=samples_per_class, seed=seed)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    activation="relu",
                    max_iter=600,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(X, y)
    return pipeline


class ExpressionClassifier:
    """Loads or trains a scikit-learn MLP model and classifies facial expressions."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        if self.model_path is not None and self.model_path.exists():
            self.pipeline: Pipeline = joblib.load(self.model_path)
        else:
            self.pipeline = train_expression_pipeline()
            if self.model_path is not None:
                self.save(self.model_path)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, target)

    def predict(
        self,
        landmark_list: Any,
        frame_width: int | None = None,
        frame_height: int | None = None,
    ) -> ExpressionPrediction:
        """Predict expression label and class probabilities for a detected face."""
        feats = extract_expression_features(
            landmark_list,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        if feats is None:
            return ExpressionPrediction(label="Unknown", confidence=0.0, probabilities={})

        probs = self.pipeline.predict_proba(feats.reshape(1, -1))[0]
        classes = list(self.pipeline.classes_)
        prob_map = {cls: float(p) for cls, p in zip(classes, probs)}
        best_idx = int(np.argmax(probs))
        return ExpressionPrediction(
            label=str(classes[best_idx]),
            confidence=float(probs[best_idx]),
            probabilities=prob_map,
        )
