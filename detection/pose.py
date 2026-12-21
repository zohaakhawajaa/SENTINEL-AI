"""Per-person pose classification using the supplied pose and XGBoost models."""

from __future__ import annotations

from models import model_registry as registry
from detection.stability import associate_pose_to_tracks


def classify_tracked_people(frame, tracked_people, pose_model, pose_classifier):
    """Return stable-track IDs mapped to pose label and model score for this frame."""
    if not tracked_people:
        return {}
    result = pose_model.predict(frame, conf=0.25, verbose=False)[0]
    boxes = result.boxes
    keypoints = result.keypoints
    if boxes is None or keypoints is None or len(boxes) == 0:
        return {}
    pose_boxes = boxes.xyxy.cpu().tolist()
    pose_points = keypoints.xyn.cpu().tolist()
    if keypoints.conf is None:
        pose_scores = [[0.0] * 17 for _ in pose_points]
    else:
        pose_scores = keypoints.conf.cpu().tolist()
    matches = associate_pose_to_tracks(
        tracked_people, pose_boxes, pose_points, pose_scores, minimum_iou=0.15
    )
    if not matches:
        return {}
    track_ids = list(matches)
    normal_probabilities = registry.predict_normal_probabilities(
        pose_classifier, [matches[track_id][0] for track_id in track_ids]
    )
    return {
        track_id: registry.classify_pose_probability(probability)
        for track_id, probability in zip(track_ids, normal_probabilities)
    }
