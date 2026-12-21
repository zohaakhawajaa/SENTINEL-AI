"""Short, cautious descriptions for model outputs shown in the UI."""

from __future__ import annotations

import cv2

from detection.stability import (
    POSE_REVIEW_MIN_SCORE,
    POSE_REVIEW_VOTES,
    is_confirmed_activity_candidate,
    is_confirmed_action_candidate,
    is_repeated_suspicious_candidate,
)


def _vote_count(confirmation: str | None) -> int:
    if not confirmation:
        return 0
    try:
        return int(confirmation.split("/", 1)[0].strip())
    except ValueError:
        return 0


def is_review_candidate(event: dict) -> bool:
    """Apply the current review thresholds when presenting saved model events."""
    signal = event.get("type") or event.get("signal", "")
    label = event.get("label")
    confidence = event.get("confidence")
    votes = _vote_count(event.get("confirmation"))

    if signal == "Behavior · loitering":
        return True
    if signal.startswith("YOLO"):
        score = confidence if confidence is not None else event.get("model_score")
        return is_confirmed_activity_candidate(label, votes, score)
    if signal.startswith("CNN + LSTM"):
        score = confidence if confidence is not None else event.get("model_score")
        return is_confirmed_action_candidate(label, votes, score)
    if signal.startswith("Pose XGBoost"):
        score = confidence if confidence is not None else event.get("model_score")
        return (
            label.strip().lower() == "suspicious"
            and votes >= POSE_REVIEW_VOTES
            and score is not None
            and score >= POSE_REVIEW_MIN_SCORE
        )

    if signal.startswith("Posture"):
        return "ground-level" in signal.lower() or "fall" in label.lower()
    return False


def person_box_label(
    track_id: int,
    stationary_seconds: float,
    possible_loitering: bool,
    action: str | None,
    activity_label: str | None,
    action_vote_count: int | None = None,
    activity_candidate_label: str | None = None,
    activity_candidate_votes: int | None = None,
    activity_candidate_confidence: float | None = None,
    activity_model_label: str | None = None,
    pose_label: str | None = None,
    pose_candidate_label: str | None = None,
    pose_votes: int | None = None,
    pose_confidence: float | None = None,
    activity_model_votes: int | None = None,
    activity_model_confidence: float | None = None,
    posture: str | None = None,
    ground_observation_seconds: float = 0.0,
    ground_review: bool = False,
) -> tuple[str, bool]:
    """Return a temporary person label and a separate cautious activity status."""
    normalized_action = (action or '').strip().lower().replace('_', '-')
    normalized_model = (activity_model_label or '').strip().lower().replace('_', '-')
    suspicious = (
        possible_loitering
        or normalized_action == 'concealing'
        or activity_label in {'victim', 'suspicious-suspect'}
        or normalized_model == 'suspicious-suspect'
        or pose_label == 'suspicious'
        or is_repeated_suspicious_candidate(
            activity_candidate_label,
            activity_candidate_votes or 0,
            activity_candidate_confidence,
        )
    )
    if suspicious:
        return f'Person {track_id}: SUSPICIOUS? REVIEW', True
    if normalized_action == 'normal' or normalized_model == 'normal-action':
        return f'Person {track_id}: NORMAL', False
    if pose_label in {'normal', 'suspicious'}:
        if pose_label == 'suspicious':
            return f'Person {track_id}: SUSPICIOUS? REVIEW', True
        return f'Person {track_id}: NORMAL (POSE ESTIMATE)', False
    return f'Person {track_id}: CHECKING', False

def draw_person_annotation(
    frame,
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
    occupied: list[tuple[int, int, int, int]] | None = None,
) -> None:
    """Draw one compact person/status badge next to the person box."""
    x1, y1, x2, y2 = box
    frame_height, frame_width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    padding = 5
    scale = 0.55
    thickness = 1
    text_width, text_height = cv2.getTextSize(label, font, scale, thickness)[0]
    while text_width + 2 * padding > frame_width - 8 and scale > 0.38:
        scale -= 0.03
        text_width, text_height = cv2.getTextSize(label, font, scale, thickness)[0]
    block_width = min(frame_width - 4, text_width + 2 * padding)
    block_height = text_height + 2 * padding
    candidates = [
        (x1, y2 + 2),
        (x1, y1 - block_height - 2),
        (x2 + 2, y1),
        (x1 - block_width - 2, y1),
        (x1, y1 + max(0, (y2 - y1 - block_height) // 2)),
    ]
    placed = []
    for candidate_x, candidate_y in candidates:
        left = min(max(0, candidate_x), max(0, frame_width - block_width))
        top = min(max(0, candidate_y), max(0, frame_height - block_height))
        right, bottom = left + block_width, top + block_height
        overlap = sum(
            max(0, min(right, ox2) - max(left, ox1))
            * max(0, min(bottom, oy2) - max(top, oy1))
            for ox1, oy1, ox2, oy2 in (occupied or [])
        )
        placed.append((overlap, left, top, right, bottom))
    _, left, top, right, bottom = min(placed, key=lambda item: item[0])
    if occupied is not None:
        occupied.append((left, top, right, bottom))
    cv2.rectangle(frame, (left, top), (left + block_width, top + block_height), color, -1)
    cv2.putText(
        frame,
        label,
        (left + padding, top + padding + text_height),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

def format_video_timestamp(seconds: float) -> str:
    milliseconds = max(0, int(round(float(seconds) * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"


def draw_video_timestamp(frame, seconds: float) -> None:
    text = f"VIDEO TIME  {format_video_timestamp(seconds)}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.65
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    frame_height, frame_width = frame.shape[:2]
    left = max(4, frame_width - text_width - 22)
    top = 10
    cv2.rectangle(
        frame,
        (left, top),
        (min(frame_width - 1, left + text_width + 18), top + text_height + baseline + 14),
        (25, 36, 48),
        -1,
    )
    cv2.putText(
        frame,
        text,
        (left + 9, top + text_height + 5),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_anomaly_score(frame, score: float) -> None:
    """Show the raw anomaly score without implying probability calibration."""
    text = f"ANOMALY SCORE {score:.3f}  (UNCALIBRATED)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, scale, thickness
    )
    left, top = 8, 7
    cv2.rectangle(
        frame,
        (left, top),
        (left + text_width + 14, top + text_height + baseline + 10),
        (25, 36, 48),
        -1,
    )
    color = (75, 85, 245) if score >= 0.5 else (80, 205, 145)
    cv2.putText(
        frame,
        text,
        (left + 7, top + text_height + 4),
        font,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def describe_event(
    signal: str,
    label: str,
    track_id: int | str | None = None,
    confirmation: str | None = None,
) -> str:
    track = f"Track {track_id}" if track_id not in (None, "", "—") else None
    normalized_label = label.strip().lower().replace("_", "-")

    if signal.startswith("YOLO"):
        descriptions = {
            "weapon": "Unverified weapon-class object box",
            "suspicious-suspect": "Possible suspicious-activity model class (unverified)",
            "victim": "Possible victim-class detection",
            "normal-action": "Normal-action class",
        }
        description = descriptions.get(
            normalized_label,
            f"YOLO class '{label}'",
        )
        if track:
            description += f" near {track}"
        confirmation_text = f" ({confirmation})" if confirmation else " (model candidate)"
        return f"{description}{confirmation_text}. Verify visually."

    if signal.startswith("Behavior") and normalized_label == "loitering":
        subject = track or "Person"
        dwell = confirmation or "the configured duration"
        return (
            f"{subject} stayed within a small area for {dwell}; "
            "possible loitering. Verify context."
        )

    if signal.startswith("CNN + LSTM"):
        subject = track or "Scene"
        confirmation_text = f" ({confirmation})" if confirmation else ""
        return (
            f"Possible {label} signal for {subject}{confirmation_text}. "
            "Verify visually."
        )

    if signal.startswith("Pose XGBoost"):
        subject = track or "Person"
        confidence_text = f" ({confirmation})" if confirmation else ""
        return (
            f"Pose classifier flagged a possible suspicious pattern for {subject}"
            f"{confidence_text}. Verify visually."
        )

    if signal.startswith("Posture"):
        subject = track or "Person"
        duration = f" ({confirmation})" if confirmation else ""
        return (
            f"{label.replace('-', ' ')} observed for {subject}{duration}; "
            "review the video for context."
        )

    if signal.startswith("Frame anomaly"):
        return "Anomaly model flagged this frame; it does not identify an action."

    return f"{signal}: {label}."


def suspicious_class_box_count(activity_counts: dict | None) -> int:
    return sum(
        count
        for label, count in (activity_counts or {}).items()
        if isinstance(label, str)
        and label.strip().lower().replace("_", "-") == "suspicious-suspect"
        and isinstance(count, int)
        and not isinstance(count, bool)
        and count > 0
    )


def video_assessment(
    events: list[dict],
    anomaly_flagged_frames: int = 0,
    people_count: int = 0,
    activity_counts: dict | None = None,
) -> tuple[str, str]:
    review_events = [event for event in events if is_review_candidate(event)]
    loitering = [
        event for event in review_events
        if event.get("type") == "Behavior · loitering"
    ]
    if loitering:
        event = loitering[0]
        track = event.get("track_id")
        subject = f"Track {track}" if track is not None else "A person"
        return "Possible loitering", f"{subject} stayed in one area; verify context."

    if review_events:
        return "Possible suspicious activity", (
            f"{len(review_events)} model-supported candidate(s); verify."
        )
    suspicious_class_boxes = suspicious_class_box_count(activity_counts)
    if anomaly_flagged_frames or suspicious_class_boxes:
        details = []
        if suspicious_class_boxes:
            details.append(
                f"{suspicious_class_boxes} suspicious-class frame boxes lacked "
                "a confirmed person-level cue"
            )
        if anomaly_flagged_frames:
            details.append(
                f"{anomaly_flagged_frames} unusual frame samples; no action identified"
            )
        return "Review required", "; ".join(details) + "."
    if people_count:
        return "No suspicious behavior flagged", (
            "No review rule was met; this does not confirm normality."
        )
    return "No people detected", "No person tracks; scene activity is undetermined."
