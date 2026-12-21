"""Run the supplied full-frame CNN/LSTM at its trained scene-level scope."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from detection.stability import (
    ACTIVITY_VOTE_WINDOW,
    confirmed_action_label,
    record_activity_vote,
)
from models import model_registry as registry


def update_scene_action(frame, model, classes, state, frame_index: int, stride: int):
    """Append a full-frame sample and update the rolling scene action consensus."""
    frames = state.setdefault("frames", deque(maxlen=registry.SEQUENCE_LENGTH))
    votes = state.setdefault("action_votes", deque(maxlen=ACTIVITY_VOTE_WINDOW))
    image = cv2.resize(frame, (registry.IMAGE_SIZE, registry.IMAGE_SIZE))
    frames.append(image.astype(np.float32) / 255.0)

    last_prediction = state.get("last_prediction_frame")
    if len(frames) < registry.SEQUENCE_LENGTH or (
        last_prediction is not None
        and frame_index - last_prediction < max(1, int(stride))
    ):
        return False

    batch = np.stack([np.stack(list(frames))]).astype(np.float32)
    scores = np.asarray(model.predict(batch, verbose=0), dtype=np.float32)
    if scores.shape != (1, len(classes)) or not np.isfinite(scores).all():
        raise ValueError(
            f"Scene LSTM returned {scores.shape}; expected (1, {len(classes)})."
        )
    best = int(np.argmax(scores[0]))
    label, confidence = classes[best], float(scores[0, best])
    vote = record_activity_vote(votes, (label, confidence))
    state["last_prediction_frame"] = frame_index
    state["candidate"] = vote["label"]
    state["vote_count"] = vote["votes"]
    state["confidence"] = vote["confidence"]
    state["action"] = confirmed_action_label(
        vote["label"], vote["votes"], vote["confidence"]
    )
    state["prediction_count"] = state.get("prediction_count", 0) + 1
    return True
