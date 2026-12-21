"""Video analysis combining YOLO detections, CNN+LSTM actions and frame anomalies."""

from __future__ import annotations

import subprocess
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from models import model_registry as registry
from detection.behavior import update_stationary_presence
from detection.anomaly import score_frame_anomaly
from detection.pose import classify_tracked_people
from detection.scene_action import update_scene_action
from detection.presentation import (
    draw_anomaly_score,
    draw_person_annotation,
    person_box_label,
)
from detection.stability import (
    MIN_CONFIRMED_TRACK_FRAMES,
    MIN_PERSON_DETECTION_CONFIDENCE,
    smooth_track_box,
    ACTIVITY_CONFIRMATION_VOTES,
    ACTIVITY_VOTE_WINDOW,
    box_iou,
    deduplicate_activity_detections,
    is_confirmed_activity_candidate,
    is_repeated_suspicious_candidate,
    match_activity_detections,
    mark_track_cue_once,
    record_activity_vote,
    reset_temporal_state_on_gap,
    sanitize_box,
    record_person_support,
    retain_confirmed_person_detections,
)

SUSPICIOUS_ACTIONS = {"concealing"}
ALERT_LABELS = {"victim", "weapon", "suspicious-suspect"}
MIN_PERSON_SUMMARY_SECONDS = 2.5


def _label_for(names, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), class_id)))
    if isinstance(names, (list, tuple)) and class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _h264_encode(source: Path, target: Path) -> bool:
    try:
        import imageio_ffmpeg

        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(source),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(target),
            ],
            check=True,
            capture_output=True,
            timeout=1800,
        )
        return target.is_file() and target.stat().st_size > 0
    except (ImportError, OSError, subprocess.SubprocessError):
        return False


def analyze_video(
    input_path: str | Path,
    output_path: str | Path,
    *,
    confidence: float = 0.5,
    lstm_stride: int = 5,
    anomaly_stride: int = 5,
    loiter_seconds_threshold: float = 30.0,
    max_frames: int | None = None,
    progress=None,
) -> dict:
    """Run all supplied models on a video and return real detections and metrics."""
    source = Path(input_path)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    def report(fraction, message: str) -> None:
        if progress is not None:
            progress(fraction, message)

    report(0.0, "Loading model checkpoints...")
    activity_model = registry.load_activity_detector()
    person_model = registry.load_person_tracker()
    pose_model = registry.load_pose_tracker()
    pose_classifier = registry.load_pose_classifier()
    action_model = registry.load_action_model()
    anomaly_model = registry.load_anomaly_model()
    action_classes = registry.read_action_classes()
    registry.reset_tracker(person_model)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {source}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 1:
        fps = 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("The video has invalid dimensions.")

    width -= width % 2
    height -= height % 2
    raw_target = target.with_name(f"{target.stem}_raw.mp4")
    writer = cv2.VideoWriter(
        str(raw_target),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create annotated video: {raw_target}")

    classes = registry.read_action_classes()
    tracks: dict[int, dict] = {}
    pending_person_support: dict[int, deque] = {}
    next_display_person_id = 1
    events: list[dict] = []
    counts: dict[str, int] = {}
    frame_index = 0
    person_detections = 0
    anomaly_scores: list[float] = []
    anomaly_flagged_samples: list[dict] = []
    scene_action_state: dict = {}
    started = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if max_frames and frame_index >= max_frames:
                break
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))

            anomaly_score = None
            if frame_index % max(1, int(anomaly_stride)) == 0:
                anomaly_score = score_frame_anomaly(frame, anomaly_model)
                anomaly_scores.append(anomaly_score)
                if anomaly_score >= registry.ANOMALY_THRESHOLD:
                    anomaly_flagged_samples.append(
                        {
                            "frame": frame_index,
                            "time_s": round(frame_index / fps, 2),
                            "score": round(anomaly_score, 4),
                        }
                    )

            activity_result = activity_model.predict(frame, conf=confidence, verbose=False)[0]
            activity_boxes = activity_result.boxes
            current_activity = []
            if activity_boxes is not None and len(activity_boxes):
                xyxy = activity_boxes.xyxy.cpu().tolist()
                class_ids = activity_boxes.cls.int().cpu().tolist()
                scores = activity_boxes.conf.cpu().tolist()
                for box, class_id, score in zip(xyxy, class_ids, scores):
                    box = sanitize_box(box, width, height)
                    if box is None:
                        continue
                    label = _label_for(activity_model.names, int(class_id))
                    current_activity.append((box, label, float(score)))
            current_activity = deduplicate_activity_detections(current_activity)
            for _, label, _ in current_activity:
                counts[label] = counts.get(label, 0) + 1

            tracked_result = person_model.track(
                frame,
                persist=True,
                classes=[0],
                conf=0.05,
                tracker=str(registry.TRACKER_CONFIG),
                verbose=False,
            )[0]
            tracked_boxes = tracked_result.boxes
            detections = []
            person_candidates = []
            detection_confidence_by_track = {}
            fallback_supported_track_ids = set()
            if tracked_boxes is not None and len(tracked_boxes):
                boxes = tracked_boxes.xyxy.cpu().tolist()
                ids = (
                    tracked_boxes.id.int().cpu().tolist()
                    if tracked_boxes.id is not None
                    else [None] * len(boxes)
                )
                detection_scores = tracked_boxes.conf.cpu().tolist()
                seen_ids = set()
                for box, track_id, score in zip(boxes, ids, detection_scores):
                    box = sanitize_box(box, width, height)
                    if box is None:
                        continue
                    if float(score) >= MIN_PERSON_DETECTION_CONFIDENCE:
                        person_candidates.append(box)
                    if track_id is not None and int(track_id) in seen_ids:
                        continue
                    detections.append((box, track_id))
                    if track_id is not None:
                        seen_ids.add(int(track_id))
                        detection_confidence_by_track[int(track_id)] = float(score)
                        if float(score) >= MIN_PERSON_DETECTION_CONFIDENCE:
                            fallback_supported_track_ids.add(int(track_id))

            activity_by_track = match_activity_detections(current_activity, detections)
            pose_by_track = (
                classify_tracked_people(frame, detections, pose_model, pose_classifier)
                if frame_index % 3 == 0
                else {}
            )
            visible_track_ids = set()
            for box, track_id in detections:
                if track_id is None:
                    continue
                track_id = int(track_id)
                support_votes = (
                    tracks[track_id].setdefault("person_support_votes", deque(maxlen=5))
                    if track_id in tracks
                    else pending_person_support.setdefault(track_id, deque(maxlen=5))
                )
                if not record_person_support(
                    support_votes,
                    track_id in fallback_supported_track_ids,
                    minimum_votes=3,
                ):
                    continue
                visible_track_ids.add(track_id)
                if track_id not in tracks:
                    tracks[track_id] = {
                        "display_person_id": None,
                        "frames_seen": max(0, sum(support_votes) - 1),
                        "person_support_votes": support_votes,
                        "frames": deque(maxlen=registry.SEQUENCE_LENGTH),
                        "predictions": [],
                        "activity_votes": deque(maxlen=ACTIVITY_VOTE_WINDOW),
                        "action_votes": deque(maxlen=ACTIVITY_VOTE_WINDOW),
                        "pose_votes": deque(maxlen=ACTIVITY_VOTE_WINDOW),
                        "posture_votes": deque(maxlen=ACTIVITY_VOTE_WINDOW),
                        "activity_alerts_emitted": set(),
                    }
                reset_temporal_state_on_gap(tracks[track_id], frame_index, fps)
                detection_score = detection_confidence_by_track.get(track_id)
                if detection_score is not None:
                    state = tracks[track_id]
                    state["detection_confidence_sum"] = (
                        state.get("detection_confidence_sum", 0.0) + detection_score
                    )
                    state["detection_confidence_count"] = (
                        state.get("detection_confidence_count", 0) + 1
                    )
                    state["last_detection_confidence"] = detection_score
                tracks[track_id]["smooth_box"] = smooth_track_box(
                    tracks[track_id].get("smooth_box"), box
                )

            detections = retain_confirmed_person_detections(
                detections,
                visible_track_ids,
            )
            person_detections += len(detections)

            for track_id in visible_track_ids:
                state = tracks[track_id]
                state["frames_seen"] = state.get("frames_seen", 0) + 1
                if (
                    state["frames_seen"] >= MIN_CONFIRMED_TRACK_FRAMES
                    and state.get("display_person_id") is None
                ):
                    state["display_person_id"] = next_display_person_id
                    next_display_person_id += 1
                matched = activity_by_track.get(track_id, [])
                detection = max(matched, key=lambda item: item[2])[1:] if matched else None
                vote_state = record_activity_vote(state["activity_votes"], detection)
                stable_label = vote_state["label"] if vote_state["confirmed"] else None
                state["stable_activity_label"] = stable_label
                state["candidate_activity_label"] = (
                    None if vote_state["confirmed"] else vote_state["label"]
                )
                state["activity_vote_count"] = vote_state["votes"]
                state["activity_support"] = vote_state["support"]
                state["stable_activity_confidence"] = (
                    vote_state["confidence"] if vote_state["confirmed"] else None
                )
                pose_detection = pose_by_track.get(track_id)
                if pose_detection is not None:
                    pose_vote = record_activity_vote(state["pose_votes"], pose_detection)
                    pose_confirmed = (
                        pose_vote["votes"] >= 4
                        and pose_vote["confidence"] is not None
                        and pose_vote["confidence"] >= 0.75
                    )
                    state["pose_label"] = pose_vote["label"] if pose_confirmed else None
                    state["pose_candidate_label"] = (
                        None if pose_confirmed else pose_vote["label"]
                    )
                    state["pose_vote_count"] = pose_vote["votes"]
                    state["pose_confidence"] = pose_vote["confidence"]
                normalized_label = (stable_label or "").lower().replace("_", "-")
                confirmed_activity = is_confirmed_activity_candidate(
                    stable_label,
                    vote_state["votes"],
                    vote_state["confidence"],
                )
                state["review_activity_label"] = (
                    normalized_label if confirmed_activity else None
                )
                repeated_suspicion = (
                    is_repeated_suspicious_candidate(
                        stable_label,
                        vote_state["votes"],
                        vote_state["confidence"],
                    )
                    and not confirmed_activity
                )
                state["unconfirmed_activity_candidate_label"] = (
                    normalized_label if repeated_suspicion else None
                )
                state["unconfirmed_activity_candidate_votes"] = (
                    vote_state["votes"] if repeated_suspicion else 0
                )
                state["unconfirmed_activity_candidate_confidence"] = (
                    vote_state["confidence"] if repeated_suspicion else None
                )
                if (
                    stable_label
                    and state.get("display_person_id") is not None
                    and normalized_label in ALERT_LABELS
                    and confirmed_activity
                    and stable_label not in state["activity_alerts_emitted"]
                ):
                    events.append(
                        {
                            "time_s": round(frame_index / fps, 2),
                            "type": "YOLO · review cue",
                            "label": stable_label,
                            "track_id": track_id,
                            "confidence": None,
                            "model_score": round(vote_state["confidence"], 4),
                            "score_semantics": "YOLO detector score; not a calibrated probability",
                            "confirmation": (
                                f"{vote_state['votes']}/{ACTIVITY_VOTE_WINDOW} frames"
                            ),
                        }
                    )
                    state["activity_alerts_emitted"].add(stable_label)
                    state["last_activity_alert_label"] = stable_label

            now_s = frame_index / fps
            frame_diagonal = float(np.hypot(width, height))
            for (x1, y1, x2, y2), track_id in detections:
                if track_id is None:
                    continue
                state = tracks.setdefault(
                    int(track_id),
                    {
                        "frames": deque(maxlen=registry.SEQUENCE_LENGTH),
                        "predictions": [],
                        "activity_votes": deque(maxlen=ACTIVITY_VOTE_WINDOW),
                        "action_votes": deque(maxlen=ACTIVITY_VOTE_WINDOW),
                        "pose_votes": deque(maxlen=ACTIVITY_VOTE_WINDOW),
                        "activity_alerts_emitted": set(),
                    },
                )
                foot_point = ((x1 + x2) / 2.0, float(y2))
                loiter_state = update_stationary_presence(
                    state,
                    foot_point,
                    now_s,
                    frame_diagonal,
                    loiter_seconds_threshold,
                )
                state["loitering_seconds"] = loiter_state["dwell_s"]
                state["possible_loitering"] = loiter_state["possible_loitering"]
                if loiter_state["newly_loitering"]:
                    events.append(
                        {
                            "time_s": round(now_s, 2),
                            "type": "Behavior · loitering",
                            "label": "loitering",
                            "track_id": int(track_id),
                            "confidence": None,
                            "confirmation": (
                                f"{loiter_state['dwell_s']:.1f}s in a small area"
                            ),
                        }
                    )
            scene_updated = update_scene_action(
                frame, action_model, action_classes, scene_action_state,
                frame_index, lstm_stride,
            )
            scene_action = scene_action_state.get("action")
            if (
                scene_updated
                and scene_action
                and scene_action.lower() in SUSPICIOUS_ACTIONS
                and mark_track_cue_once(scene_action_state, "action_alert_emitted")
            ):
                events.append(
                    {
                        "time_s": round(frame_index / fps, 2),
                        "type": "CNN + LSTM scene review cue",
                        "label": scene_action,
                        "track_id": None,
                        "confidence": None,
                        "model_score": round(scene_action_state["confidence"], 4),
                        "score_semantics": "LSTM output score; not calibrated confidence",
                        "confirmation": (
                            f"{scene_action_state['vote_count']}/{ACTIVITY_VOTE_WINDOW} "
                            "scene windows"
                        ),
                    }
                )

            annotated = frame.copy()
            if anomaly_score is not None:
                draw_anomaly_score(annotated, anomaly_score)
            annotation_regions = []
            drawn_person_boxes = []
            for (x1, y1, x2, y2), track_id in detections:
                if track_id is None:
                    continue
                elif int(track_id) in tracks:
                    state = tracks[int(track_id)]
                    if state.get("display_person_id") is None:
                        continue
                    x1, y1, x2, y2 = state.get("smooth_box", [x1, y1, x2, y2])
                    action = state.get("stable_action_label")
                    dwell = state.get("loitering_seconds", 0.0)
                    label, review = person_box_label(
                        int(state.get("display_person_id", track_id)),
                        dwell,
                        state.get("possible_loitering", False),
                        action,
                        state.get("review_activity_label"),
                        state.get("action_vote_count"),
                        state.get("unconfirmed_activity_candidate_label"),
                        state.get("unconfirmed_activity_candidate_votes"),
                        state.get("unconfirmed_activity_candidate_confidence"),
                        state.get("stable_activity_label"),
                        state.get("pose_label"),
                        state.get("pose_candidate_label"),
                        state.get("pose_vote_count", 0),
                        state.get("pose_confidence"),
                        state.get("activity_vote_count"),
                        state.get("stable_activity_confidence"),
                        None,
                        0.0,
                        False,
                    )
                    color = (75, 85, 245) if review else (
                        (50, 155, 90) if label.endswith("NORMAL") else (0, 155, 220)
                    )
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    draw_person_annotation(
                        annotated,
                        (x1, y1, x2, y2),
                        label,
                        color,
                        annotation_regions,
                    )
                    drawn_person_boxes.append([x1, y1, x2, y2])

            for candidate in person_candidates:
                if any(box_iou(candidate, drawn) >= 0.35 for drawn in drawn_person_boxes):
                    continue
                x1, y1, x2, y2 = candidate
                color = (0, 190, 255)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                draw_person_annotation(
                    annotated,
                    candidate,
                    "Person · CHECKING",
                    color,
                    annotation_regions,
                )

            confirmed_boxes = [box for box, track_id in detections if track_id is not None]
            for candidate in person_candidates:
                if any(box_iou(candidate, confirmed) >= 0.35 for confirmed in confirmed_boxes):
                    continue
                x1, y1, x2, y2 = candidate
                color = (0, 190, 255)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                draw_person_annotation(
                    annotated,
                    candidate,
                    "Person · CHECKING",
                    color,
                    annotation_regions,
                )

            writer.write(annotated)
            frame_index += 1

            if frame_index % 10 == 0:
                limit = min(total_frames, max_frames) if max_frames else total_frames
                fraction = min(1.0, frame_index / limit) if limit else None
                report(fraction, f"Analyzing frame {frame_index} · {len(detections)} people tracked")
    finally:
        capture.release()
        writer.release()

    if frame_index == 0 or not raw_target.is_file() or raw_target.stat().st_size == 0:
        raw_target.unlink(missing_ok=True)
        raise RuntimeError("No video frames were processed.")

    browser_playable = _h264_encode(raw_target, target)
    if browser_playable:
        raw_target.unlink(missing_ok=True)
    else:
        raw_target.replace(target)

    track_summaries = []
    for track_id, state in sorted(tracks.items()):
        if (
            state.get("frames_seen", 0) < MIN_CONFIRMED_TRACK_FRAMES
            or state.get("frames_seen", 0)
            < max(MIN_CONFIRMED_TRACK_FRAMES, int(round(fps * MIN_PERSON_SUMMARY_SECONDS)))
            or state.get("display_person_id") is None
        ):
            continue
        track_summaries.append(
            {
                "track_id": track_id,
                "display_person_id": state.get("display_person_id", track_id),
                "frames_seen": state.get("frames_seen", 0),
                "action": "Scene-level only; not assigned to this person",
                "action_candidate": "â€”",
                "pose_label": state.get("pose_label"),
                "pose_candidate_label": state.get("pose_candidate_label"),
                "pose_votes": state.get("pose_vote_count", 0),
                "pose_confidence": state.get("pose_confidence"),
                "pose_model_score": None,
                "pose_score_semantics": "XGBoost output score; not calibrated confidence",
                "posture": None,
                "posture_candidate": None,
                "posture_votes": 0,
                "ground_observation_seconds": 0.0,
                "detection_confidence": state.get("last_detection_confidence"),
                "detection_confidence_mean": (
                    round(
                        state.get("detection_confidence_sum", 0.0)
                        / state.get("detection_confidence_count", 1),
                        4,
                    )
                    if state.get("detection_confidence_count")
                    else None
                ),
                "pose_normal_predictions": sum(
                    label == "normal" for label, _ in state.get("pose_votes", [])
                ),
                "pose_suspicious_predictions": sum(
                    label == "suspicious" for label, _ in state.get("pose_votes", [])
                ),
                "activity_class": state.get("stable_activity_label"),
                "activity_class_votes": state.get("activity_vote_count", 0),
                "activity_class_confidence": None,
                "activity_class_model_score": state.get("stable_activity_confidence"),
                "yolo_class": (
                    state.get("stable_activity_label")
                    if is_confirmed_activity_candidate(
                        state.get("stable_activity_label"),
                        state.get("activity_vote_count", 0),
                        state.get("stable_activity_confidence"),
                    )
                    else None
                ),
                "yolo_class_votes": (
                    state.get("activity_vote_count", 0)
                    if is_confirmed_activity_candidate(
                        state.get("stable_activity_label"),
                        state.get("activity_vote_count", 0),
                        state.get("stable_activity_confidence"),
                    )
                    else 0
                ),
                "activity_candidate_label": state.get(
                    "unconfirmed_activity_candidate_label"
                ),
                "activity_candidate_votes": state.get(
                    "unconfirmed_activity_candidate_votes", 0
                ),
                "activity_candidate_confidence": None,
                "activity_candidate_model_score": state.get(
                    "unconfirmed_activity_candidate_confidence"
                ),
                "confidence": None,
                "action_model_score": None,
                "action_model_score_semantics": "scene-level only; not attributed to this person",
                "windows": 0,
                "action_vote_count": 0,
                "action_consensus_confidence": None,
                "action_consensus_model_score": None,
                "loitering_seconds": round(state.get("loitering_seconds", 0.0), 1),
                "possible_loitering": state.get("possible_loitering", False),
            }
        )

    report(1.0, "Analysis complete.")
    return {
        "review_policy_version": 8,
        "source": source.name,
        "output_path": str(target),
        "status": "complete",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "frames_processed": frame_index,
        "fps": fps,
        "duration_s": round(frame_index / fps, 2),
        "processing_s": round(time.perf_counter() - started, 2),
        "person_detections": person_detections,
        "tracks": track_summaries,
        "scene_action": {
            "action": scene_action_state.get("action"),
            "candidate": scene_action_state.get("candidate"),
            "score": scene_action_state.get("confidence"),
            "votes": scene_action_state.get("vote_count", 0),
            "windows": scene_action_state.get("prediction_count", 0),
        },
        "activity_counts": counts,
        # Keep the legacy percentage key empty; anomaly_score_mean is uncalibrated.
        "anomaly_mean": None,
        "anomaly_score_mean": (
            round(float(np.mean(anomaly_scores)), 4) if anomaly_scores else None
        ),
        "anomaly_score_semantics": "uncalibrated model score in [0, 1], not a probability",
        "pose_score_semantics": "XGBoost output score; not calibrated confidence",
        "anomaly_flagged_frames": sum(score >= registry.ANOMALY_THRESHOLD for score in anomaly_scores),
        "anomaly_samples": len(anomaly_scores),
        "anomaly_flagged_samples": anomaly_flagged_samples[:1000],
        "events": events[:2000],
        "browser_playable": browser_playable,
        "model_info": {
            "activity_detector": registry.YOLO_WEIGHTS.name,
            "frame_anomaly_model": registry.ANOMALY_MODEL_PATH.name,
            "person_tracker": registry.PERSON_WEIGHTS.name,
            "pose_estimator": registry.POSE_WEIGHTS.name,
            "pose_classifier": registry.POSE_CLASSIFIER_PATH.name,
            "temporal_model": registry.ACTION_MODEL_PATH.name,
            "action_classes": classes,
            "temporal_scope": "full-frame scene sequence; not person-attributed",
        },
        "settings": {
            "confidence": confidence,
            "lstm_stride": lstm_stride,
            "anomaly_stride": anomaly_stride,
            "loiter_seconds_threshold": loiter_seconds_threshold,
            "max_frames": max_frames,
        },
    }
