"""Temporal confirmation helpers for frame-level YOLO class predictions."""

from __future__ import annotations

import math
from collections import defaultdict, deque

import numpy as np

ACTIVITY_VOTE_WINDOW = 5
ACTIVITY_CONFIRMATION_VOTES = 3
WEAPON_REVIEW_MIN_VOTES = 4
WEAPON_REVIEW_MIN_CONFIDENCE = 0.80
ACTION_REVIEW_MIN_CONFIDENCE = 0.65
MAX_TRACK_GAP_SECONDS = 1.5
POSE_REVIEW_VOTES = 4
POSE_REVIEW_MIN_SCORE = 0.75
MIN_PERSON_DETECTION_CONFIDENCE = 0.25
MIN_CONFIRMED_TRACK_FRAMES = 8


def _iou(first: list[int], second: list[int]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    if intersection == 0:
        return 0.0
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def box_iou(first, second) -> float:
    """Public IoU helper for matching existing detector boxes."""
    return _iou(list(first), list(second))


def associate_pose_to_tracks(
    tracked_people: list[tuple[list[int], int | None]],
    pose_boxes: list[list[int]],
    pose_points: list,
    pose_scores: list,
    minimum_iou: float = 0.15,
) -> dict[int, tuple[list, list]]:
    """Join pose observations to tracked person boxes with one-to-one IoU matching."""
    pairs = []
    for person_box, track_id in tracked_people:
        if track_id is None:
            continue
        for index, pose_box in enumerate(pose_boxes):
            if index >= len(pose_points) or index >= len(pose_scores):
                continue
            overlap = _iou(person_box, pose_box)
            if overlap >= minimum_iou:
                pairs.append((overlap, int(track_id), index))
    result = {}
    used_pose = set()
    for overlap, track_id, index in sorted(pairs, reverse=True):
        if track_id in result or index in used_pose:
            continue
        result[track_id] = (pose_points[index], pose_scores[index])
        used_pose.add(index)
    return result


def sanitize_box(box, frame_width: int, frame_height: int) -> list[int] | None:
    """Clip an xyxy box to the frame and reject non-finite or degenerate boxes."""
    if frame_width <= 1 or frame_height <= 1 or len(box) != 4:
        return None
    try:
        coordinates = [float(value) for value in box]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in coordinates):
        return None
    x1 = max(0, min(frame_width - 1, math.floor(coordinates[0])))
    y1 = max(0, min(frame_height - 1, math.floor(coordinates[1])))
    x2 = max(0, min(frame_width, math.ceil(coordinates[2])))
    y2 = max(0, min(frame_height, math.ceil(coordinates[3])))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return [x1, y1, x2, y2]


def has_person_pose_evidence(
    keypoint_scores,
    *,
    corroborated_by_person_detector: bool = False,
    minimum_visible_keypoints: int = 10,
    minimum_keypoint_score: float = 0.20,
) -> bool:
    """Require a usable human pose or independent person-detector support."""
    if corroborated_by_person_detector:
        return True
    try:
        scores = np.asarray(keypoint_scores, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return False
    if scores.size != 17 or not np.isfinite(scores).all():
        return False
    return int(np.count_nonzero(scores >= minimum_keypoint_score)) >= minimum_visible_keypoints


def record_person_support(votes, detector_supported: bool, minimum_votes: int = 2) -> bool:
    """Require repeated independent person-detector support before tracking a person."""
    if votes.maxlen is None:
        raise ValueError("Person support votes must use a bounded deque.")
    votes.append(bool(detector_supported))
    return sum(votes) >= minimum_votes


def retain_confirmed_person_detections(detections, confirmed_track_ids):
    """Prevent unconfirmed and untracked boxes from entering later pipeline stages."""
    confirmed = {int(track_id) for track_id in confirmed_track_ids}
    return [
        (box, int(track_id))
        for box, track_id in detections
        if track_id is not None and int(track_id) in confirmed
    ]


def smooth_track_box(previous, current, alpha: float = 0.65) -> list[int]:
    """Apply a light current-frame-weighted EMA to an existing temporary track box."""
    if previous is None or len(previous) != 4:
        return [int(value) for value in current]
    alpha = max(0.0, min(1.0, float(alpha)))
    return [
        int(round(alpha * float(now) + (1.0 - alpha) * float(before)))
        for before, now in zip(previous, current)
    ]


def estimate_posture(
    keypoints,
    keypoint_scores,
    box: list[int] | tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> str | None:
    """Estimate a coarse posture from visible COCO pose points; this is not a fall classifier."""
    import numpy as np

    points = np.asarray(keypoints, dtype=np.float32)
    scores = np.asarray(keypoint_scores, dtype=np.float32).reshape(-1)
    if points.shape != (17, 2) or scores.shape != (17,):
        return None
    x1, y1, x2, y2 = box
    box_width, box_height = max(1, x2 - x1), max(1, y2 - y1)
    absolute = points * np.asarray([frame_width, frame_height], dtype=np.float32)
    local = (absolute - np.asarray([x1, y1], dtype=np.float32)) / np.asarray(
        [box_width, box_height], dtype=np.float32
    )
    visible = scores >= 0.35
    if not visible[[5, 6, 11, 12]].all():
        return None
    shoulder = local[[5, 6]].mean(axis=0)
    hip = local[[11, 12]].mean(axis=0)
    torso_dx = abs(float(shoulder[0] - hip[0]))
    torso_dy = abs(float(shoulder[1] - hip[1]))
    aspect = box_width / box_height

    # A lying estimate requires a broad box and near-horizontal shoulder/hip axis.
    if aspect >= 0.95 and torso_dx >= 0.16 and torso_dy <= 0.32:
        return "lying-down"

    knee_ids = [13, 14]
    ankle_ids = [15, 16]
    knees_visible = visible[knee_ids].sum()
    ankles_visible = visible[ankle_ids].sum()
    if knees_visible:
        knee_y = float(local[knee_ids][visible[knee_ids], 1].mean())
        hip_to_knee = knee_y - float(hip[1])
        if hip_to_knee < 0.18:
            return "crouching"

    if box_height >= box_width * 1.15 and torso_dx >= 0.20:
        return "bending"
    if ankles_visible and torso_dy >= 0.22:
        return "standing"
    return None


def update_posture_state(
    state: dict,
    posture: str | None,
    frame_index: int,
    fps: float,
    *,
    votes_required: int = 3,
    vote_window: int = 5,
    ground_hold_seconds: float = 1.0,
) -> dict:
    """Smooth posture observations and retain ground-level review state over time."""
    from collections import deque

    votes = state.setdefault("posture_votes", deque(maxlen=vote_window))
    if not hasattr(votes, "maxlen") or votes.maxlen != vote_window:
        votes = state["posture_votes"] = deque(votes, maxlen=vote_window)
    votes.append(posture)
    support: dict[str, int] = defaultdict(int)
    for item in votes:
        if item:
            support[item] += 1
    previous = state.get("stable_posture")
    candidate = max(support, key=support.get) if support else None
    stable = candidate if support.get(candidate, 0) >= votes_required else previous
    state["posture_candidate"] = candidate
    state["posture_votes_count"] = support.get(candidate, 0) if candidate else 0
    state["stable_posture"] = stable

    time_s = frame_index / max(float(fps), 1.0)
    if stable == "lying-down":
        if state.get("ground_since_s") is None:
            state["ground_since_s"] = time_s
            state["ground_transition_from"] = previous
        duration = max(0.0, time_s - state["ground_since_s"])
    else:
        state.pop("ground_since_s", None)
        state.pop("ground_transition_from", None)
        state.pop("ground_review_emitted", None)
        duration = 0.0
    transition = state.get("ground_transition_from") in {
        "standing", "bending", "crouching"
    }
    ground_review = stable == "lying-down" and duration >= ground_hold_seconds
    possible_fall = ground_review and transition
    state["ground_observation_seconds"] = duration
    return {
        "posture": stable,
        "candidate": candidate,
        "votes": state["posture_votes_count"],
        "ground_observation": ground_review,
        "possible_fall": possible_fall,
        "duration_s": duration,
        "emit_review": ground_review and not state.get("ground_review_emitted", False),
    }


def deduplicate_activity_detections(
    detections: list[tuple[list[int], str, float]],
    iou_threshold: float = 0.7,
) -> list[tuple[list[int], str, float]]:
    """Suppress same-class overlapping boxes while preserving distinct classes."""
    indexed = list(enumerate(detections))
    kept: list[tuple[int, tuple[list[int], str, float]]] = []
    for index, detection in sorted(indexed, key=lambda item: item[1][2], reverse=True):
        box, label, _ = detection
        normalized_label = label.strip().lower().replace("_", "-")
        if any(
            normalized_label == existing.strip().lower().replace("_", "-")
            and _iou(box, existing_box) >= iou_threshold
            for _, (existing_box, existing, _) in kept
        ):
            continue
        kept.append((index, detection))
    return [detection for _, detection in sorted(kept)]


def match_activity_detections(
    activity_detections: list[tuple[list[int], str, float]],
    tracked_people: list[tuple[list[int], int | None]],
) -> dict[int, list[tuple[list[int], str, float]]]:
    """Associate activity boxes with a tracked person only when spatially supported."""
    matches: dict[int, list[tuple[list[int], str, float]]] = defaultdict(list)
    for box, label, confidence in activity_detections:
        if label.strip().lower().replace("_", "-") == "weapon":
            continue
        center_x = (box[0] + box[2]) / 2
        center_y = (box[1] + box[3]) / 2
        candidates = []
        for person_box, track_id in tracked_people:
            if track_id is None:
                continue
            contains_center = (
                person_box[0] <= center_x <= person_box[2]
                and person_box[1] <= center_y <= person_box[3]
            )
            overlap = _iou(box, person_box)
            detection_area = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
            intersection_width = max(
                0,
                min(box[2], person_box[2]) - max(box[0], person_box[0]),
            )
            intersection_height = max(
                0,
                min(box[3], person_box[3]) - max(box[1], person_box[1]),
            )
            intersection_area = intersection_width * intersection_height
            coverage = intersection_area / detection_area if detection_area else 0.0
            if overlap >= 0.2 or (contains_center and coverage >= 0.9):
                candidates.append((overlap + (0.02 if contains_center else 0.0), int(track_id)))
        if candidates:
            candidates.sort(reverse=True)
            if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.04:
                continue
            _, track_id = candidates[0]
            matches[track_id].append((box, label, confidence))
    return dict(matches)


def reset_temporal_state_on_gap(state: dict, frame_index: int, fps: float) -> bool:
    """Clear per-track temporal votes when an ID reappears after a long gap."""
    previous = state.get("last_seen_frame")
    state["last_seen_frame"] = frame_index
    if previous is None or frame_index - previous <= max(1, round(fps * MAX_TRACK_GAP_SECONDS)):
        return False

    for key in (
        "frames", "activity_votes", "action_votes", "pose_votes", "posture_votes",
        "predictions",
    ):
        value = state.get(key)
        if hasattr(value, "clear"):
            value.clear()
    for key in (
        "stable_activity_label",
        "candidate_activity_label",
        "activity_support",
        "stable_activity_confidence",
        "review_activity_label",
        "unconfirmed_activity_candidate_label",
        "unconfirmed_activity_candidate_votes",
        "unconfirmed_activity_candidate_confidence",
        "stable_action_label",
        "action_vote_count",
        "action_consensus_confidence",
        "last_action",
        "last_confidence",
        "action",
        "confidence",
        "last_pred_frame",
        "last_prediction_frame",
        "pose_label",
        "pose_candidate_label",
        "pose_vote_count",
        "pose_confidence",
        "pose_event_emitted",
        "stable_posture",
        "posture_candidate",
        "posture_votes_count",
        "ground_since_s",
        "ground_transition_from",
        "ground_observation_seconds",
        "ground_review_emitted",
        "smooth_box",
        "action_alert_emitted",
        "last_activity_alert_label",
        "stationary_anchor",
        "stationary_since_s",
        "stationary_last_seen_s",
        "loiter_event_emitted",
    ):
        state.pop(key, None)
    if isinstance(state.get("predictions"), int):
        state["predictions"] = 0
    state["frames_seen"] = 0
    state["pose_normal_predictions"] = 0
    state["pose_suspicious_predictions"] = 0
    state["activity_alerts_emitted"] = set()
    return True


def anomaly_score_from_output(model_output: float) -> float:
    """Convert the legacy model output to its uncalibrated 0–1 anomaly score."""
    value = float(model_output)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Anomaly model output must be a finite value from 0 to 1.")
    return 1.0 - value


def mark_track_cue_once(state: dict, cue_key: str) -> bool:
    """Allow one review cue per temporary track episode, preventing alert spam."""
    if state.get(cue_key, False):
        return False
    state[cue_key] = True
    return True


def retain_confirmed_label(
    state: dict,
    key: str,
    candidate: str | None,
    confirmed: bool,
) -> str | None:
    """Keep a confirmed temporal label until an opposing label is confirmed."""
    if confirmed and candidate is not None:
        state[key] = candidate
    return state.get(key)


def reset_action_sequence_on_gap(
    state: dict,
    frame_index: int,
    max_missing_frames: int = 2,
) -> bool:
    """Require near-consecutive crops before the LSTM can score a sequence."""
    previous = state.get("last_crop_frame")
    state["last_crop_frame"] = frame_index
    if previous is None or frame_index - previous <= max_missing_frames + 1:
        return False
    frames = state.get("frames")
    if hasattr(frames, "clear"):
        frames.clear()
    votes = state.get("action_votes")
    if hasattr(votes, "clear"):
        votes.clear()
    for key in (
        "stable_action_label",
        "action_vote_count",
        "action_consensus_confidence",
        "last_action",
        "last_confidence",
        "last_pred_frame",
        "last_prediction_frame",
        "action_alert_emitted",
    ):
        state.pop(key, None)
    return True


def record_activity_vote(
    votes: deque[tuple[str, float] | None],
    detection: tuple[str, float] | None,
) -> dict:
    """Append one class prediction and return its rolling consensus."""
    votes.append(detection)
    support: dict[str, list[float]] = defaultdict(list)
    for vote in votes:
        if vote is not None:
            support[vote[0]].append(vote[1])

    if not support:
        return {
            "label": None,
            "confidence": None,
            "votes": 0,
            "confirmed": False,
            "support": {},
        }

    label = max(
        support,
        key=lambda name: (len(support[name]), sum(support[name]) / len(support[name])),
    )
    count = len(support[label])
    return {
        "label": label,
        "confidence": sum(support[label]) / count,
        "votes": count,
        "confirmed": count >= ACTIVITY_CONFIRMATION_VOTES,
        "support": {name: len(scores) for name, scores in support.items()},
    }


def is_confirmed_activity_candidate(
    label: str | None,
    vote_count: int,
    confidence: float | None,
) -> bool:
    """Apply class-specific temporal and confidence thresholds to YOLO outputs."""
    normalized_label = (label or "").strip().lower().replace("_", "-")
    if (
        normalized_label not in {"weapon", "victim", "suspicious-suspect"}
        or vote_count < ACTIVITY_CONFIRMATION_VOTES
    ):
        return False
    if normalized_label == "weapon":
        return (
            vote_count >= WEAPON_REVIEW_MIN_VOTES
            and confidence is not None
            and confidence >= WEAPON_REVIEW_MIN_CONFIDENCE
        )
    if normalized_label == "suspicious-suspect":
        return (
            vote_count >= 4
            and confidence is not None
            and confidence >= 0.85
        )
    return confidence is not None and confidence >= 0.75


def is_repeated_suspicious_candidate(
    label: str | None,
    vote_count: int,
    confidence: float | None,
) -> bool:
    """Keep repeated lower-confidence suspicion boxes visible as unconfirmed cues."""
    normalized_label = (label or "").strip().lower().replace("_", "-")
    return (
        normalized_label == "suspicious-suspect"
        and vote_count >= ACTIVITY_CONFIRMATION_VOTES
        and confidence is not None
        and confidence >= ACTION_REVIEW_MIN_CONFIDENCE
    )


def is_confirmed_action_candidate(
    label: str | None,
    vote_count: int,
    confidence: float | None,
) -> bool:
    """Keep the supplied action model's low-confidence labels as candidates only."""
    normalized_label = (label or "").strip().lower().replace("_", "-")
    return (
        normalized_label == "concealing"
        and vote_count >= ACTIVITY_CONFIRMATION_VOTES
        and confidence is not None
        and confidence >= ACTION_REVIEW_MIN_CONFIDENCE
    )


def is_confirmed_normal_action(
    label: str | None,
    vote_count: int,
    confidence: float | None,
) -> bool:
    """Require repeated model support before showing a normal-activity estimate."""
    normalized_label = (label or "").strip().lower().replace("_", "-")
    return (
        normalized_label == "normal"
        and vote_count >= ACTIVITY_CONFIRMATION_VOTES
        and confidence is not None
        and confidence >= ACTION_REVIEW_MIN_CONFIDENCE
    )


def confirmed_action_label(
    label: str | None,
    vote_count: int,
    confidence: float | None,
) -> str | None:
    """Return a displayable action only after its class-specific consensus rule."""
    if is_confirmed_action_candidate(label, vote_count, confidence):
        return label
    if is_confirmed_normal_action(label, vote_count, confidence):
        return label
    return None
