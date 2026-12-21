"""Threaded camera-frame inference for server USB and browser video sources."""

from __future__ import annotations

import threading
import time
import traceback
from queue import Empty, Full, Queue
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from models import model_registry as registry
from detection.behavior import update_stationary_presence
from detection.anomaly import score_frame_anomaly
from detection.pose import classify_tracked_people
from detection.scene_action import update_scene_action
from detection.pipeline import (
    ALERT_LABELS,
    SUSPICIOUS_ACTIONS,
    _label_for,
)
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


class LiveMonitor:
    """Capture and analyze webcam frames without blocking Streamlit reruns."""

    def __init__(
        self,
        device_index: int = 0,
        confidence: float = 0.5,
        lstm_stride: int = 5,
        anomaly_stride: int = 5,
        loiter_seconds_threshold: float = 30.0,
        browser_frames: bool = False,
    ) -> None:
        self.device_index = device_index
        self.confidence = confidence
        self.lstm_stride = lstm_stride
        self.anomaly_stride = anomaly_stride
        self.loiter_seconds_threshold = loiter_seconds_threshold
        self.browser_frames = browser_frames
        self._frame_queue: Queue[np.ndarray] = Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._state: dict = {}

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("This webcam monitor is already running.")
        self._stop_event.clear()
        self._state = {
            "running": True,
            "status": (
                "Loading models for browser camera..."
                if self.browser_frames
                else "Loading models and opening webcam..."
            ),
            "frame_jpeg": None,
            "frames_processed": 0,
            "people_visible": 0,
            "tracks": [],
            "activity_counts": {},
            "anomaly_score": None,
            "anomaly_flagged_frames": 0,
            "events": [],
            "error": None,
            "started_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._thread = threading.Thread(target=self._run, name="sentinel-webcam", daemon=True)
        self._thread.start()

    def submit_frame(self, frame: np.ndarray) -> None:
        """Submit the latest browser camera frame, dropping stale queued frames."""
        if not self.browser_frames or frame is None or self._stop_event.is_set():
            return
        try:
            self._frame_queue.put_nowait(frame)
        except Full:
            try:
                self._frame_queue.get_nowait()
            except Empty:
                pass
            try:
                self._frame_queue.put_nowait(frame)
            except Full:
                pass

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                **self._state,
                "tracks": list(self._state.get("tracks", [])),
                "activity_counts": dict(self._state.get("activity_counts", {})),
                "events": list(self._state.get("events", [])),
            }

    def _update(self, **values) -> None:
        with self._lock:
            self._state.update(values)

    def _run(self) -> None:
        capture = None
        try:
            activity_model = registry.load_activity_detector()
            person_model = registry.load_person_tracker()
            pose_model = registry.load_pose_tracker()
            pose_classifier = registry.load_pose_classifier()
            action_model = registry.load_action_model()
            anomaly_model = registry.load_anomaly_model()
            action_classes = registry.read_action_classes()
            registry.reset_tracker(person_model)

            if not self.browser_frames:
                capture = cv2.VideoCapture(self.device_index)
                if not capture.isOpened():
                    raise RuntimeError(
                        f"Could not open USB camera index {self.device_index}. "
                        "This mode can only use a camera attached to the computer running "
                        "Sentinel AI. On a hosted app, choose Browser camera instead."
                    )
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            fps = 25.0
            self._update(
                status=(
                    "Monitoring browser camera"
                    if self.browser_frames
                    else "Monitoring server USB camera"
                )
            )

            tracks: dict[int, dict] = {}
            pending_person_support: dict[int, deque] = {}
            next_display_person_id = 1
            activity_counts: dict[str, int] = {}
            events: list[dict] = []
            frame_index = 0
            anomaly_score = None
            anomaly_flagged_frames = 0
            scene_action_state: dict = {}

            while not self._stop_event.is_set():
                if self.browser_frames:
                    try:
                        frame = self._frame_queue.get(timeout=0.5)
                        ok = True
                    except Empty:
                        continue
                else:
                    ok, frame = capture.read()
                if not ok or frame is None:
                    raise RuntimeError("The webcam stopped returning frames.")

                height, width = frame.shape[:2]
                now_s = time.monotonic()
                frame_diagonal = float(np.hypot(width, height))
                if frame_index % max(1, int(self.anomaly_stride)) == 0:
                    anomaly_score = score_frame_anomaly(frame, anomaly_model)
                    if anomaly_score >= registry.ANOMALY_THRESHOLD:
                        anomaly_flagged_frames += 1
                activity_result = activity_model.predict(
                    frame,
                    conf=self.confidence,
                    verbose=False,
                )[0]
                current_activity = []
                boxes = activity_result.boxes
                if boxes is not None and len(boxes):
                    coordinates = boxes.xyxy.cpu().tolist()
                    class_ids = boxes.cls.int().cpu().tolist()
                    scores = boxes.conf.cpu().tolist()
                    for coordinates_for_box, class_id, score in zip(
                        coordinates, class_ids, scores
                    ):
                        coordinates_for_box = sanitize_box(
                            coordinates_for_box,
                            width,
                            height,
                        )
                        if coordinates_for_box is None:
                            continue
                        label = _label_for(activity_model.names, int(class_id))
                        current_activity.append((coordinates_for_box, label, float(score)))
                current_activity = deduplicate_activity_detections(current_activity)
                for _, label, _ in current_activity:
                    activity_counts[label] = activity_counts.get(label, 0) + 1

                tracking_result = person_model.track(
                    frame,
                    persist=True,
                    classes=[0],
                    conf=0.05,
                    tracker=str(registry.TRACKER_CONFIG),
                    verbose=False,
                )[0]
                person_boxes = tracking_result.boxes
                detections = []
                detection_confidence_by_track = {}
                fallback_supported_track_ids = set()
                if person_boxes is not None and len(person_boxes):
                    coordinates = person_boxes.xyxy.cpu().tolist()
                    ids = (
                        person_boxes.id.int().cpu().tolist()
                        if person_boxes.id is not None
                        else [None] * len(coordinates)
                    )
                    detection_scores = person_boxes.conf.cpu().tolist()
                    seen_ids = set()
                    for box, track_id, score in zip(coordinates, ids, detection_scores):
                        box = sanitize_box(box, width, height)
                        if box is None:
                            continue
                        if track_id is not None and int(track_id) in seen_ids:
                            continue
                        detections.append((box, track_id))
                        if track_id is not None:
                            track_id = int(track_id)
                            seen_ids.add(track_id)
                            detection_confidence_by_track[track_id] = float(score)
                            if float(score) >= MIN_PERSON_DETECTION_CONFIDENCE:
                                fallback_supported_track_ids.add(track_id)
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
                            "predictions": 0,
                            "activity_votes": deque(maxlen=ACTIVITY_VOTE_WINDOW),
                            "action_votes": deque(maxlen=ACTIVITY_VOTE_WINDOW),
                            "pose_votes": deque(maxlen=ACTIVITY_VOTE_WINDOW),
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

                for track_id in visible_track_ids:
                    state = tracks[track_id]
                    state["last_seen_frame"] = frame_index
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
                        and state.get("last_activity_alert_label")
                        not in (None, stable_label)
                    ):
                        state["last_activity_alert_label"] = None
                    if (
                        stable_label
                        and state.get("display_person_id") is not None
                        and normalized_label in ALERT_LABELS
                        and is_confirmed_activity_candidate(
                            stable_label,
                            vote_state["votes"],
                            vote_state["confidence"],
                        )
                        and stable_label not in state["activity_alerts_emitted"]
                    ):
                        events.append(
                            {
                                "time": datetime.now().strftime("%H:%M:%S"),
                                "frame": frame_index,
                                "signal": "YOLO · review cue",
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

                for (x1, y1, x2, y2), track_id in detections:
                    state = tracks.get(int(track_id)) if track_id is not None else None
                    if state is None:
                        continue
                    loiter_state = update_stationary_presence(
                        state,
                        ((x1 + x2) / 2.0, float(y2)),
                        now_s,
                        frame_diagonal,
                        self.loiter_seconds_threshold,
                    )
                    state["loitering_seconds"] = loiter_state["dwell_s"]
                    state["possible_loitering"] = loiter_state["possible_loitering"]
                    if loiter_state["newly_loitering"]:
                        events.append(
                            {
                                "time": datetime.now().strftime("%H:%M:%S"),
                                "frame": frame_index,
                                "signal": "Behavior · loitering",
                                "label": "loitering",
                                "track_id": int(track_id),
                                "confidence": None,
                                "confirmation": (
                                    f"{loiter_state['dwell_s']:.1f}s in a small area"
                                ),
                            }
                        )

                for track_id, state in list(tracks.items()):
                    if frame_index - state.get("last_seen_frame", frame_index) > 300:
                        del tracks[track_id]

                scene_updated = update_scene_action(
                    frame, action_model, action_classes, scene_action_state,
                    frame_index, self.lstm_stride,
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
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "frame": frame_index,
                            "signal": "CNN + LSTM scene review cue",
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
                for (x1, y1, x2, y2), track_id in detections:
                    if track_id is None:
                        continue
                    if int(track_id) not in tracks:
                        continue
                    state = tracks[int(track_id)]
                    if state.get("display_person_id") is None:
                        continue
                    x1, y1, x2, y2 = state.get("smooth_box", [x1, y1, x2, y2])
                    action = state.get("stable_action_label")
                    dwell = state.get("loitering_seconds", 0.0)
                    label, review = person_box_label(
                        state.get("display_person_id", track_id),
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

                encoded, jpeg = cv2.imencode(
                    ".jpg",
                    annotated,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 82],
                )
                if not encoded:
                    raise RuntimeError("Could not encode the live camera frame for display.")

                track_summaries = [
                    {
                        "Track": track_id,
                        "Person": f"Person {state.get('display_person_id', track_id)}",
                        "Status": person_box_label(
                            state.get("display_person_id", track_id),
                            state.get("loitering_seconds", 0.0),
                            state.get("possible_loitering", False),
                            state.get("stable_action_label"),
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
                        )[0].split(":", 1)[-1].strip(),
                        "Stationary": (
                            f"{state.get('loitering_seconds', 0.0):.1f}s"
                        ),
                        "Detection score": state.get("last_detection_confidence"),
                    }
                    for track_id, state in sorted(tracks.items())
                    if state.get("frames_seen", 0) >= MIN_CONFIRMED_TRACK_FRAMES
                    and state.get("display_person_id") is not None
                ]
                people_visible = sum(
                    track_id is not None
                    and tracks.get(int(track_id), {}).get("display_person_id") is not None
                    for _, track_id in detections
                )
                self._update(
                    status=(
                        "Monitoring browser camera"
                        if self.browser_frames
                        else "Monitoring server USB camera"
                    ),
                    frame_jpeg=jpeg.tobytes(),
                    frames_processed=frame_index + 1,
                    people_visible=people_visible,
                    tracks=track_summaries,
                    activity_counts=dict(activity_counts),
                    anomaly_score=anomaly_score,
                    anomaly_flagged_frames=anomaly_flagged_frames,
                    anomaly_score_semantics=(
                        "uncalibrated model score in [0, 1], not a probability"
                    ),
                    pose_score_semantics="XGBoost output score; not calibrated confidence",
                    scene_action={
                        "action": scene_action_state.get("action"),
                        "candidate": scene_action_state.get("candidate"),
                        "score": scene_action_state.get("confidence"),
                        "votes": scene_action_state.get("vote_count", 0),
                        "windows": scene_action_state.get("prediction_count", 0),
                    },
                    events=list(events[-100:]),
                )
                frame_index += 1
        except Exception as exc:
            self._update(
                status="Monitor stopped with an error",
                error=f"{type(exc).__name__}: {exc}",
                error_trace=traceback.format_exc(),
            )
        finally:
            if capture is not None:
                capture.release()
            state = self.snapshot()
            self._update(
                running=False,
                status=state.get("status", "Monitor stopped")
                if state.get("error")
                else "Monitor stopped",
            )
