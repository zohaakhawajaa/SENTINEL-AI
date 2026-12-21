"""Load the supplied detection and temporal-classification checkpoints."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_ROOT = Path(__file__).resolve().parent / "checkpoints"
RELATED_ROOT = Path(os.environ.get("SENTINEL_LSTM_DIR", str(CHECKPOINT_ROOT)))
POSE_ROOT = Path(os.environ.get("SENTINEL_POSE_DIR", str(CHECKPOINT_ROOT)))

YOLO_WEIGHTS = PROJECT_ROOT / "best.pt"
ANOMALY_MODEL_PATH = PROJECT_ROOT / "abnormalevent.h5"
PERSON_WEIGHTS = RELATED_ROOT / "yolov8n.pt"
POSE_WEIGHTS = POSE_ROOT / "yolo11s-pose.pt"
POSE_CLASSIFIER_PATH = POSE_ROOT / "trained_model.json"
TRACKER_CONFIG = Path(__file__).resolve().parent / "sentinel_bytetrack.yaml"
ACTION_MODEL_PATH = RELATED_ROOT / "action_recognition_model.h5"
ACTION_CLASSES_PATH = RELATED_ROOT / "action_classes.txt"
ANOMALY_THRESHOLD = 0.5
SEQUENCE_LENGTH = 20
IMAGE_SIZE = 128
ANOMALY_IMAGE_SIZE = 64


def checkpoint_info() -> list[dict]:
    checkpoints = [
        ("YOLO activity detector", YOLO_WEIGHTS, "Custom activity/object labels"),
        ("Person tracker detector", PERSON_WEIGHTS, "YOLOv8 COCO person boxes + ByteTrack IDs"),
        ("Frame anomaly model", ANOMALY_MODEL_PATH, "Binary 64×64 grayscale classifier"),
        ("YOLO11 pose estimator", POSE_WEIGHTS, "17-keypoint person pose estimation"),
        ("Pose behavior classifier", POSE_CLASSIFIER_PATH, "Normal vs suspicious XGBoost estimate"),
        ("CNN + LSTM action model", ACTION_MODEL_PATH, "20-frame scene action classification"),
    ]
    return [
        {
            "name": name,
            "path": path,
            "exists": path.is_file(),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 1) if path.is_file() else 0,
            "role": role,
        }
        for name, path, role in checkpoints
    ]


def read_action_classes() -> list[str]:
    if not ACTION_CLASSES_PATH.is_file():
        raise FileNotFoundError(f"Action class list not found: {ACTION_CLASSES_PATH}")
    classes = [
        line.strip()
        for line in ACTION_CLASSES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not classes:
        raise ValueError(f"No action classes found in {ACTION_CLASSES_PATH}")
    return classes


@lru_cache(maxsize=1)
def load_activity_detector():
    if not YOLO_WEIGHTS.is_file():
        raise FileNotFoundError(f"YOLO activity checkpoint not found: {YOLO_WEIGHTS}")
    from ultralytics import YOLO

    return YOLO(str(YOLO_WEIGHTS))


@lru_cache(maxsize=1)
def load_person_tracker():
    if not PERSON_WEIGHTS.is_file():
        raise FileNotFoundError(
            f"YOLO person checkpoint not found: {PERSON_WEIGHTS}. "
            "Set SENTINEL_LSTM_DIR to the folder containing yolov8n.pt."
        )
    from ultralytics import YOLO

    return YOLO(str(PERSON_WEIGHTS))


@lru_cache(maxsize=1)
def load_pose_tracker():
    if not POSE_WEIGHTS.is_file():
        raise FileNotFoundError(
            f"YOLO pose checkpoint not found: {POSE_WEIGHTS}. "
            "Set SENTINEL_POSE_DIR to the folder containing yolo11s-pose.pt."
        )
    from ultralytics import YOLO

    return YOLO(str(POSE_WEIGHTS))


@lru_cache(maxsize=1)
def load_pose_classifier():
    if not POSE_CLASSIFIER_PATH.is_file():
        raise FileNotFoundError(
            f"Pose behavior model not found: {POSE_CLASSIFIER_PATH}. "
            "Set SENTINEL_POSE_DIR to the folder containing trained_model.json."
        )
    import xgboost as xgb

    model = xgb.Booster()
    model.load_model(str(POSE_CLASSIFIER_PATH))
    return model


def predict_normal_probabilities(model, keypoints) -> list[float]:
    """Predict Normal probabilities from YOLO's normalized 17-point poses."""
    import xgboost as xgb

    rows = []
    for points in keypoints:
        array = np.asarray(points, dtype=np.float32)
        if array.shape != (17, 2) or not np.isfinite(array).all():
            rows.append(np.zeros(34, dtype=np.float32))
        else:
            rows.append(array.reshape(34))
    if not rows:
        return []

    feature_names = [name for point in range(17) for name in (f"x{point}", f"y{point}")]
    matrix = xgb.DMatrix(np.asarray(rows), feature_names=feature_names)
    probabilities = np.asarray(model.predict(matrix), dtype=np.float32).reshape(-1)
    if len(probabilities) != len(rows) or not np.isfinite(probabilities).all():
        raise ValueError("Pose behavior model returned invalid probabilities.")
    return [float(np.clip(value, 0.0, 1.0)) for value in probabilities]


def classify_pose_probability(probability: float) -> tuple[str, float]:
    """Convert the project's documented XGBoost target mapping to a label/score."""
    value = float(probability)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Pose classifier returned an invalid probability.")
    return ("normal", value) if value >= 0.5 else ("suspicious", 1.0 - value)


@lru_cache(maxsize=1)
def load_action_model():
    if not ACTION_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"CNN+LSTM checkpoint not found: {ACTION_MODEL_PATH}. "
            "Set SENTINEL_LSTM_DIR to the folder containing the LSTM files."
        )
    import keras

    return keras.models.load_model(str(ACTION_MODEL_PATH), compile=False)


@lru_cache(maxsize=1)
def load_anomaly_model():
    if not ANOMALY_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Frame anomaly checkpoint not found: {ANOMALY_MODEL_PATH}")
    import keras

    return keras.models.load_model(str(ANOMALY_MODEL_PATH), compile=False)


def reset_tracker(model) -> None:
    model.predictor = None
