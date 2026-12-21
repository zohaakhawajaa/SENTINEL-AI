"""Frame-level anomaly scoring for the supplied grayscale CNN checkpoint."""

from __future__ import annotations

import cv2
import numpy as np

from detection.stability import anomaly_score_from_output
from models import model_registry as registry


def score_frame_anomaly(frame, model) -> float:
    """Return the legacy model's uncalibrated anomaly score for one full frame."""
    grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(
        grayscale,
        (registry.ANOMALY_IMAGE_SIZE, registry.ANOMALY_IMAGE_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    batch = resized.astype(np.float32)[None, ..., None] / 255.0
    outputs = np.asarray(model.predict(batch, verbose=0), dtype=np.float32)
    if outputs.shape != (1, 2) or not np.isfinite(outputs).all():
        raise ValueError(f"Frame anomaly model returned invalid output: {outputs.shape}")
    # The checkpoint's existing score contract treats output column 0 as normal.
    return anomaly_score_from_output(float(outputs[0, 0]))
