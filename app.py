"""Sentinel AI local video-analysis dashboard.

Run with: streamlit run app.py
"""

from __future__ import annotations

import hashlib
import html
import importlib.util
import json
import os
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from detection.pipeline import analyze_video
from detection.live_monitor import LiveMonitor
from detection.presentation import (
    describe_event,
    is_review_candidate,
    suspicious_class_box_count,
    video_assessment,
)
from models import model_registry as registry

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
UPLOADS = OUTPUTS / "uploads"
VIDEOS = OUTPUTS / "videos"
RESULTS = OUTPUTS / "results"
HISTORY = OUTPUTS / "history.json"
PAGES = ("Overview", "Live monitor", "Analyze video", "Results", "Models")

st.set_page_config(
    page_title="Sentinel AI · Activity Detection",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    :root {
      --ink:#16314a; --muted:#60748a; --accent:#087f8c; --line:#dbe6ef;
      --page:#f4f8fc; --surface:#ffffff; --nav:#e4f1ff; --nav-muted:#506a86;
    }
    html, body, [class*="css"] { font-family:'DM Sans',Inter,system-ui,sans-serif; }
    [data-testid="stAppViewContainer"] {
      background:linear-gradient(180deg,#f8fbff 0,var(--page) 360px);color:var(--ink);
    }
    [data-testid="stHeader"] { background:transparent; }
    [data-testid="stSidebar"] {
      background:var(--nav);border-right:1px solid #c4d9ee;
      min-width:17rem !important;width:17rem !important;
    }
    [data-testid="stSidebar"] > div:first-child {
      background:var(--nav);width:17rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] label { color:#1e3854; }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:var(--nav-muted); }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
      border:1px solid transparent;border-radius:12px;padding:6px 9px;
      transition:background .15s ease,border-color .15s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
      background:#d7eafb;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
      background:#cfe5f8;border-color:#bad7ef;box-shadow:inset 3px 0 0 var(--accent);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label p { color:#1e3854; }
    [data-testid="stSidebar"] hr { border-color:#c4d9ee; }
    .block-container { max-width:1320px;padding-top:2rem;padding-bottom:3rem; }
    h1,h2,h3 { color:var(--ink) !important;letter-spacing:-.035em; }
    h2 { margin-top:1.6rem; }
    .brand { display:flex;align-items:center;gap:12px;padding:12px 4px 22px;
      margin-bottom:14px;border-bottom:1px solid #c4d9ee; }
    .brand-mark { width:42px;height:42px;border-radius:14px;display:grid;place-items:center;
      color:#126a83;font-size:23px;background:#c7e5f7;border:1px solid #a8cfe9;
      box-shadow:0 4px 10px rgba(27,88,130,.08); }
    .brand-title { font-size:18px;font-weight:800;color:var(--ink); }
    .brand-sub { font-size:10px;letter-spacing:.16em;text-transform:uppercase;color:#536b84; }
    .side-model-state { display:inline-block;padding:3px 8px;border-radius:99px;
      font-size:9px;font-weight:750;letter-spacing:.04em;white-space:nowrap; }
    .side-model-ready { color:#17634f;background:#d9f3e8;border:1px solid #b5e5d0; }
    .side-model-missing { color:#9e332c;background:#ffebe8;border:1px solid #f3c3bd; }
    .hero { position:relative;isolation:isolate;overflow:hidden;
      border:1px solid #bdd6ee;border-radius:24px;padding:32px 36px;margin-bottom:24px;
      background:linear-gradient(120deg,#d9efff 0%,#e9f5ff 58%,#e0f6f3 100%);
      box-shadow:0 14px 32px rgba(31,83,121,.09); }
    .hero:after { content:"";position:absolute;z-index:0;width:260px;height:260px;
      right:-85px;top:-155px;border-radius:50%;background:rgba(255,255,255,.5); }
    .hero > * { position:relative;z-index:1; }
    .kicker { display:inline-flex;align-items:center;border:1px solid #c4e7e2;
      border-radius:99px;padding:5px 10px;background:rgba(255,255,255,.58);
      color:#087f8c;font-size:10px;font-weight:800;letter-spacing:.16em;text-transform:uppercase; }
    .hero h1 { margin:8px 0;max-width:22ch;font-size:clamp(25px,2.5vw,36px);
      line-height:1.1;overflow-wrap:anywhere;color:var(--ink) !important; }
    .hero p { color:#405c78;font-size:14px;max-width:780px;line-height:1.7;margin:0; }
    .panel { border:1px solid var(--line);border-radius:20px;padding:21px 23px;
      background:var(--surface);height:100%;box-shadow:0 7px 22px rgba(25,57,88,.045);
      transition:box-shadow .18s ease,border-color .18s ease,transform .18s ease; }
    .assessment-banner { border:1px solid;border-radius:22px;padding:24px 28px;margin:0 0 18px;
      box-shadow:0 9px 24px rgba(25,57,88,.06); }
    .assessment-banner.review { border-color:#edcf98;background:linear-gradient(115deg,#fff8e9,#fffdf8); }
    .assessment-banner.alert { border-color:#efb7b2;background:linear-gradient(115deg,#fff0ee,#fffafa); }
    .assessment-banner.quiet { border-color:#b9dfd0;background:linear-gradient(115deg,#ecf8f2,#fbfefc); }
    .assessment-kicker { color:#64788b;font-size:10px;font-weight:850;letter-spacing:.16em;text-transform:uppercase; }
    .assessment-title { color:var(--ink);font-size:clamp(29px,4vw,46px);font-weight:850;
      letter-spacing:-.045em;line-height:1.06;margin:8px 0;overflow-wrap:anywhere; }
    .assessment-note { color:#526a80;font-size:14px;line-height:1.55;margin:0;max-width:920px; }
    .evidence-chip { display:inline-block;border:1px solid #d4e0e8;background:rgba(255,255,255,.75);
      border-radius:999px;padding:6px 10px;margin:12px 6px 0 0;color:#36516b;font-size:11px;font-weight:700; }
    .metric-label { color:#667b90;text-transform:uppercase;letter-spacing:.13em;font-size:10px;font-weight:800; }
    .metric-value { font-size:clamp(25px,2.5vw,34px);font-weight:800;color:var(--ink);
      margin-top:10px;line-height:1.05;letter-spacing:-.04em; }
    .metric-note { color:var(--muted);font-size:12px;margin-top:8px;line-height:1.5; }
    .pipeline-step { display:flex;align-items:flex-start;gap:12px;padding:15px 0;
      border-bottom:1px solid #edf2f7; }
    .pipeline-step:last-child { border-bottom:0;padding-bottom:0; }
    .step-index { flex:none;width:34px;height:34px;display:grid;place-items:center;
      border:1px solid #c8e0f4;border-radius:11px;background:#edf7ff;color:#176b94;
      font-size:11px;font-weight:800; }
    .step-copy b { display:block;color:var(--ink);font-size:13px; }
    .step-copy p { margin:3px 0 0;color:var(--muted);font-size:12px;line-height:1.55; }
    .context-item { display:flex;align-items:flex-start;gap:11px;padding:13px 0;
      border-bottom:1px solid #edf2f7; }
    .context-item:last-child { border-bottom:0;padding-bottom:0; }
    .context-dot { flex:none;width:9px;height:9px;margin-top:5px;border-radius:50%; }
    .context-dot.normal { background:#35a879;box-shadow:0 0 0 4px #e6f6ef; }
    .context-dot.review { background:#e2a33b;box-shadow:0 0 0 4px #fff5e3; }
    .context-dot.unknown { background:#7b91a8;box-shadow:0 0 0 4px #edf2f7; }
    .context-item p { margin:0;color:var(--muted);font-size:12px;line-height:1.55; }
    .context-item strong { display:block;color:var(--ink);font-size:12px;margin-bottom:2px; }
    .tag { display:inline-block;border:1px solid #c5e1e4;background:#edf8f7;color:#126a71;
      border-radius:99px;padding:5px 11px;font-size:11px;font-weight:650;margin:2px; }
    .tag-warn { border-color:#f0c4c0;background:#fff2f0;color:#a52a22; }
    div.stButton>button,div.stFormSubmitButton>button {
      color:#fff;border:1px solid #087f8c;border-radius:11px;background:#087f8c;
      font-weight:700;padding:.66rem 1.15rem;transition:background .15s ease,transform .15s ease;
    }
    div.stButton>button:hover,div.stFormSubmitButton>button:hover {
      background:#066d78;border-color:#066d78;color:#fff;transform:translateY(-1px);
    }
    [data-testid="stFileUploaderDropzone"] {
      border:1px dashed #8db9c2;border-radius:16px;background:#f8fbfc;
      transition:border-color .15s ease,background .15s ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover { border-color:var(--accent);background:#f0f9fc; }
    [data-testid="stVideo"] video { border-radius:16px;border:1px solid var(--line); }
    [data-testid="stDataFrame"] { border:1px solid var(--line);border-radius:13px;overflow:hidden; }
    [data-testid="stExpander"] details { border:1px solid var(--line);border-radius:13px;background:#fff; }
    [data-testid="stAlert"] { border-radius:13px; }
    [data-testid="stCaptionContainer"] { color:var(--muted); }
    code { color:#126a71;background:#eff6f7; }
    :focus-visible { outline:3px solid rgba(8,127,140,.35);outline-offset:2px; }
    @media (hover:hover) {
      .panel:hover { border-color:#c5d9ec;box-shadow:0 12px 28px rgba(25,57,88,.08);
        transform:translateY(-2px); }
    }
    @media (max-width:760px) {
      .block-container { padding:1.2rem 1rem 2rem; }
      .hero { padding:23px 21px;border-radius:18px; }
      .hero h1 { font-size:25px;white-space:normal;overflow-wrap:anywhere; }
      .hero p { font-size:13px; }
      .panel { padding:17px;border-radius:17px; }
      .pipeline-step { padding:12px 0; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _read_history() -> list[dict]:
    if not HISTORY.is_file():
        return []
    try:
        items = json.loads(HISTORY.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return items if isinstance(items, list) else []


def _runtime_dependencies() -> dict[str, bool]:
    return {
        "Ultralytics / YOLO": importlib.util.find_spec("ultralytics") is not None,
        "TensorFlow": importlib.util.find_spec("tensorflow") is not None,
        "Keras": importlib.util.find_spec("keras") is not None,
        "PyTorch": importlib.util.find_spec("torch") is not None,
        "OpenCV": importlib.util.find_spec("cv2") is not None,
        "XGBoost": importlib.util.find_spec("xgboost") is not None,
        "Browser camera streaming": importlib.util.find_spec("streamlit_webrtc") is not None,
    }


def _save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _hero(kicker: str, title: str, description: str = "") -> None:
    description_markup = (
        f"<p>{html.escape(description)}</p>" if description else ""
    )
    st.markdown(
        f'<div class="hero"><div class="kicker">{html.escape(kicker)}</div>'
        f"<h1>{html.escape(title)}</h1>{description_markup}</div>",
        unsafe_allow_html=True,
    )


def _metric(label: str, value, note: str, color: str) -> None:
    st.markdown(
        f'<div class="panel" style="border-top:2px solid {color}">'
        f'<div class="metric-label">{html.escape(label)}</div>'
        f'<div class="metric-value">{html.escape(str(value))}</div>'
        f'<div class="metric-note">{html.escape(note)}</div></div>',
        unsafe_allow_html=True,
    )


def _assessment_banner(title: str, note: str, evidence: list[str]) -> None:
    normalized = title.lower()
    tone = (
        "alert"
        if "possible suspicious" in normalized or "possible loitering" in normalized
        else "review"
        if "review" in normalized
        else "quiet"
        if "no suspicious" in normalized
        else "review"
    )
    chips = "".join(
        f'<span class="evidence-chip">{html.escape(item)}</span>'
        for item in evidence
    )
    st.markdown(
        f'<div class="assessment-banner {tone}">'
        f'<div class="assessment-kicker">Video assessment</div>'
        f'<div class="assessment-title">{html.escape(title)}</div>'
        f'<p class="assessment-note">{html.escape(note)}</p>{chips}</div>',
        unsafe_allow_html=True,
    )


def _sidebar() -> str:
    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="brand-mark">◈</div><div>'
            '<div class="brand-title">Sentinel AI</div>'
            '<div class="brand-sub">Video intelligence</div></div></div>',
            unsafe_allow_html=True,
        )
        page = st.radio("Workspace", PAGES, label_visibility="collapsed")
        st.divider()
        st.caption("MODEL CHECKPOINTS")
        for item in registry.checkpoint_info():
            state = "ON DISK" if item["exists"] else "MISSING"
            state_class = "side-model-ready" if item["exists"] else "side-model-missing"
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;padding:5px 0;gap:8px">'
                f'<span style="font-size:12px;color:#1e3854">{html.escape(item["name"])}</span>'
                f'<span class="side-model-state {state_class}">{state}</span></div>',
                unsafe_allow_html=True,
            )
        st.divider()
        missing_dependencies = [
            name for name, installed in _runtime_dependencies().items() if not installed
        ]
        if missing_dependencies:
            st.warning("Runtime packages missing: " + ", ".join(missing_dependencies))
        st.caption("Local processing only")
    return page


def _save_upload(uploaded) -> Path:
    data = uploaded.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:16]
    safe_name = Path(uploaded.name).name
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / f"{digest}_{safe_name}"
    if not path.exists():
        path.write_bytes(data)
    return path


def _overview() -> None:
    _hero(
        "Overview",
        "Suspicious activity detection",
        "Local video review that tracks people and surfaces repeated behavior cues for human review.",
    )
    records = _read_history()
    total = len(records)
    signals = sum(int(record.get("alert_count", 0)) for record in records)
    frames = sum(int(record.get("frames_processed", 0)) for record in records)
    a, b, c = st.columns(3, gap="medium")
    with a:
        _metric("Videos analyzed", total, "Saved locally", "#3b8dcc")
    with b:
        _metric("Signals recorded", signals, "Includes legacy model signals", "#d9a13b")
    with c:
        _metric("Frames reviewed", f"{frames:,}", "Total analyzed", "#39a58e")
    st.write("")
    left, right = st.columns([1.2, 1], gap="medium")
    with left:
        st.markdown('<div class="panel"><div class="kicker">Analysis pipeline</div>', unsafe_allow_html=True)
        st.markdown(
            """
                <div class="pipeline-step"><span class="step-index">01</span><div class="step-copy">
                <b>YOLO activity detector</b><p>Finds trained frame classes; repeated cues are still unverified.</p></div></div>
                <div class="pipeline-step"><span class="step-index">02</span><div class="step-copy">
                <b>Person tracking + pose</b><p>Assigns track IDs and extracts 17 body keypoints.</p></div></div>
                <div class="pipeline-step"><span class="step-index">03</span><div class="step-copy">
                <b>Pose behavior model</b><p>XGBoost estimates normal or suspicious pose patterns.</p></div></div>
                <div class="pipeline-step"><span class="step-index">04</span><div class="step-copy">
                <b>CNN + LSTM scene estimate</b><p>Scores 20 full-frame samples; does not identify which person acted.</p></div></div>
                <div class="pipeline-step"><span class="step-index">05</span><div class="step-copy">
                <b>Frame anomaly model</b><p>Scores unusual frames; does not name an action or person.</p></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown('<div class="panel"><div class="kicker">Important context</div>', unsafe_allow_html=True)
        st.markdown(
            """
                <div class="context-item"><span class="context-dot normal"></span><p>
                <strong>Model suggests normal activity</strong>Repeated model agreement, not proof.</p></div>
                <div class="context-item"><span class="context-dot review"></span><p>
                <strong>Possible concealment or loitering</strong>A prompt for human review.</p></div>
                <div class="context-item"><span class="context-dot unknown"></span><p>
                <strong>Activity unconfirmed</strong>Available signals did not meet review rules.</p></div>
            """,
                unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    st.write("")
    st.subheader("Recent analyses")
    if records:
        st.dataframe(
            [
                {
                    "Video": item.get("source", "-"),
                    "Analyzed": item.get("created_at", "-").replace("T", " "),
                    "Frames": item.get("frames_processed", 0),
                    "People": item.get("people_tracked", 0),
                    "Signals": item.get("alert_count", 0),
                }
                for item in reversed(records[-8:])
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No analyses yet.")


def _analyze() -> None:
    _hero(
        "Video analysis",
        "Analyze a clip",
        "Upload a short clip to review person tracks, activity estimates, and an annotated export.",
    )
    uploaded = st.file_uploader(
        "Drop a video here",
        type=["mp4", "avi", "mov", "mkv"],
        help="Short clips run faster.",
    )
    if uploaded is None:
        st.caption("MP4, AVI, MOV or MKV · Short clips run faster.")
        return

    dependencies = _runtime_dependencies()
    missing_dependencies = [
        name
        for name, installed in dependencies.items()
        if not installed and name != "Browser camera streaming"
    ]
    if missing_dependencies:
        st.warning(
            "Install missing packages from `requirements.txt` and restart: "
            + ", ".join(missing_dependencies)
        )

    input_path = _save_upload(uploaded)
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        st.error("Can't open video. Try an H.264 MP4.")
        return
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    duration = frame_count / fps if fps > 0 else 0

    tags = [
        f'<span class="tag">{html.escape(uploaded.name)}</span>',
        f'<span class="tag">{width} × {height}</span>',
        f'<span class="tag">{fps:.1f} fps</span>',
        f'<span class="tag">{duration:.1f} sec</span>',
    ]
    st.markdown("".join(tags), unsafe_allow_html=True)
    st.video(input_path)

    with st.expander("Analysis settings", expanded=False):
        left, middle, right, fourth = st.columns(4)
        confidence = left.slider(
            "YOLO confidence",
            0.1,
            0.9,
            0.5,
            0.05,
            help="Start near 0.5. Values above 0.8 can suppress weaker detections; lower values may add false positives.",
        )
        lstm_stride = middle.slider(
            "LSTM inference stride", 2, 10, 5,
            help="Classify every N frames after the first 20-frame sequence.",
        )
        anomaly_stride = right.slider("Anomaly sampling stride", 1, 15, 5)
        loiter_seconds_threshold = fourth.number_input(
            "Loiter review threshold (seconds)",
            min_value=5,
            max_value=600,
            value=30,
            step=5,
            help="Possible loitering requires a tracked person to stay in a small image area this long.",
        )
        max_frames = st.number_input(
            "Maximum frames (0 = entire video)",
            min_value=0,
            value=0,
            step=100,
        )

    if st.button(
        "Run video analysis",
        type="primary",
        use_container_width=True,
        disabled=bool(missing_dependencies),
    ):
        VIDEOS.mkdir(parents=True, exist_ok=True)
        output_path = VIDEOS / f"{input_path.stem}_{datetime.now():%Y%m%d_%H%M%S}.mp4"
        progress = st.progress(0, text="Preparing analysis...")

        def update_progress(fraction, message: str) -> None:
            progress.progress(
                min(100, max(0, int((fraction or 0) * 100))),
                text=message,
            )

        try:
            result = analyze_video(
                input_path,
                output_path,
                confidence=confidence,
                lstm_stride=lstm_stride,
                anomaly_stride=anomaly_stride,
                loiter_seconds_threshold=float(loiter_seconds_threshold),
                max_frames=int(max_frames) or None,
                progress=update_progress,
            )
        except Exception as exc:
            progress.empty()
            st.error(f"Analysis could not complete: {type(exc).__name__}: {exc}")
            with st.expander("Technical details"):
                st.code(traceback.format_exc())
            return

        result_path = RESULTS / f"{output_path.stem}.json"
        _save_json(result_path, result)
        records = _read_history()
        history_record = {
            "source": uploaded.name,
            "created_at": result["created_at"],
            "frames_processed": result["frames_processed"],
            "people_tracked": len(result["tracks"]),
            "alert_count": len(result["events"]),
            "output_path": result["output_path"],
            "result_path": str(result_path),
        }
        records.append(history_record)
        _save_json(HISTORY, records)
        _save_json(OUTPUTS / "latest_result.json", result)
        st.session_state["latest_result"] = result
        st.success("Analysis complete. View results.")
        st.rerun()


@st.fragment(run_every="1s")
def _live_status_panel(monitor: LiveMonitor) -> None:
    snapshot = monitor.snapshot()
    if snapshot.get("error"):
        st.error(snapshot["error"])
        if snapshot.get("error_trace"):
            with st.expander("Technical details"):
                st.code(snapshot["error_trace"])
    if snapshot.get("frame_jpeg"):
        left, right = st.columns([1.7, 1], gap="medium")
        with left:
            st.image(snapshot["frame_jpeg"], caption="Live annotated camera feed", use_container_width=True)
        with right:
            st.markdown("#### Live status")
            st.write(snapshot["status"])
            st.metric("Frames analyzed", f"{snapshot['frames_processed']:,}")
            st.metric("People visible", snapshot["people_visible"])
            st.metric("Review signals", len(snapshot["events"]))
    elif snapshot.get("running"):
        st.info(snapshot["status"])

    if snapshot.get("tracks"):
        st.subheader("People")
        st.caption(
            "The action model only knows concealing, loitering, and normal. "
            "Statuses are limited model cues, not identity or intent."
        )
        st.dataframe(snapshot["tracks"], use_container_width=True, hide_index=True)
    live_suspicious_boxes = suspicious_class_box_count(snapshot.get("activity_counts"))
    if live_suspicious_boxes:
        st.warning(
            f"The custom YOLO model has produced {live_suspicious_boxes} "
            "suspicious-class frame boxes. These repeat across frames and are "
            "unverified cues, not confirmed activity."
        )
    if snapshot.get("activity_counts"):
        with st.expander("Raw model details (unverified)", expanded=False):
            st.caption(
                "Per-frame boxes repeat across frames; anomaly scores do not name an action."
            )
            st.dataframe(
                [
                    {
                        "Model label": {
                            "weapon": "Weapon-class box (unverified)",
                            "suspicious-suspect": "Broad suspicion class (unverified)",
                        }.get(label, label),
                        "Frame boxes": amount,
                    }
                    for label, amount in snapshot["activity_counts"].items()
                ],
                use_container_width=True,
                hide_index=True,
            )
            score = snapshot.get("anomaly_score")
            st.caption(
                "Latest uncalibrated frame anomaly score: "
                + (f"{score:.3f}" if score is not None else "not available")
                + f"; {snapshot.get('anomaly_flagged_frames', 0)} sampled frames "
                + "crossed the current review threshold. It does not identify a person or action."
            )
        scene = snapshot.get("scene_action", {})
        st.caption(
            "Scene LSTM: "
            + (scene.get("action") or f"candidate {scene.get('candidate')}")
            if scene.get("action") or scene.get("candidate")
            else "Scene LSTM: collecting the first 20 frames"
        )
    if snapshot.get("events"):
        st.subheader("Recent review signals")
        st.dataframe(
            [
                {
                    "Time": event["time"],
                    "Frame": event["frame"],
                    "Signal": event["signal"],
                    "Result": describe_event(
                        event.get("signal", event.get("type", "Model")),
                        event["label"],
                        event.get("track_id"),
                        event.get("confirmation"),
                    ),
                    "Track": event.get("track_id", "—"),
                    "Confidence": (
                        f"{event['confidence']:.1%}"
                        if event.get("confidence") is not None
                        else "—"
                    ),
                    "Confirmation": event.get("confirmation", "—"),
                }
                for event in reversed(snapshot["events"])
            ],
            use_container_width=True,
            hide_index=True,
        )
    if snapshot.get("running"):
        if st.button("Stop live monitoring", type="secondary", key="stop_live_monitor"):
            monitor.stop()
            st.session_state["live_monitor"] = None
            st.rerun()
    elif snapshot.get("status") == "Monitor stopped":
        st.info("Camera stopped.")


def _live_monitor() -> None:
    _hero(
        "Live monitor",
        "Camera monitor",
        "Use a browser camera on a phone or hosted app, or a USB camera attached to this computer.",
    )
    st.warning(
        "Monitor only authorized cameras. Verify every alert."
    )
    st.info(
        "Model labels are candidates. Loitering uses sustained stationary tracking."
    )
    dependencies = _runtime_dependencies()
    missing_dependencies = [
        name
        for name, installed in dependencies.items()
        if not installed and name != "Browser camera streaming"
    ]
    if missing_dependencies:
        st.warning(
            "Missing packages. Install from `requirements.txt` and restart: "
            + ", ".join(missing_dependencies)
        )

    existing = st.session_state.get("live_monitor")
    is_running = existing is not None and existing.snapshot().get("running", False)
    source_mode = st.radio(
        "Camera source",
        ("Browser camera (phone or hosted app)", "USB camera on this computer"),
        horizontal=True,
        disabled=is_running,
        key="live_camera_source",
    )
    controls, details = st.columns([1, 2], gap="medium")
    with controls:
        device_index = 0
        if source_mode == "USB camera on this computer":
            device_index = st.number_input(
                "USB camera index",
                min_value=0,
                max_value=10,
                value=0,
                step=1,
                help="This camera must be attached to the computer running Sentinel AI.",
                disabled=is_running,
            )
        confidence = st.slider(
            "Detection confidence",
            0.1,
            0.9,
            0.5,
            0.05,
            help="Start near 0.5. Values above 0.8 can suppress weaker detections; lower values may add false positives.",
            disabled=is_running,
        )
    with details:
        lstm_stride = st.slider(
            "LSTM inference stride (frames)",
            2,
            10,
            5,
            disabled=is_running,
            help="Starts after 20 frames, then runs every N frames.",
        )
        anomaly_stride = st.slider(
            "Anomaly sampling stride (frames)",
            1,
            15,
            5,
            disabled=is_running,
            help="Lower values use more processing power.",
        )
        loiter_seconds_threshold = st.number_input(
            "Loiter review threshold (seconds)",
            min_value=5,
            max_value=600,
            value=30,
            step=5,
            disabled=is_running,
            help="Possible loitering requires staying in a small image area this long.",
        )

    start_disabled = bool(missing_dependencies) or is_running
    browser_mode = source_mode == "Browser camera (phone or hosted app)"
    browser_streaming_missing = browser_mode and not dependencies["Browser camera streaming"]
    if browser_streaming_missing:
        st.warning("Install `streamlit-webrtc` from requirements.txt to use a browser camera.")
    start_disabled = start_disabled or browser_streaming_missing
    if not is_running and st.button(
        "Prepare browser camera" if browser_mode else "Start USB camera monitoring",
        type="primary",
        use_container_width=True,
        disabled=start_disabled,
    ):
        monitor = LiveMonitor(
            device_index=int(device_index),
            confidence=float(confidence),
            lstm_stride=int(lstm_stride),
            anomaly_stride=int(anomaly_stride),
            loiter_seconds_threshold=float(loiter_seconds_threshold),
            browser_frames=browser_mode,
        )
        st.session_state["live_monitor"] = monitor
        monitor.start()
        st.rerun()

    if existing is not None:
        if existing.browser_frames and existing.snapshot().get("running"):
            from streamlit_webrtc import WebRtcMode, webrtc_streamer

            _load_turn_settings_from_secrets()
            st.caption(
                "Allow camera access when your browser asks. Frames are sent to the "
                "Sentinel server for analysis; use HTTPS on a deployed app."
            )
            webrtc_streamer(
                key="sentinel-browser-camera",
                mode=WebRtcMode.SENDRECV,
                video_frame_callback=_browser_camera_callback(existing),
                media_stream_constraints={
                    "video": {
                        "width": {"ideal": 640},
                        "height": {"ideal": 480},
                        "frameRate": {"ideal": 12, "max": 15},
                    },
                    "audio": False,
                },
                rtc_configuration={
                    "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
                },
                async_processing=True,
            )
        _live_status_panel(existing)


def _load_turn_settings_from_secrets() -> None:
    """Expose optional Streamlit secrets to streamlit-webrtc's TURN lookup."""
    try:
        key_id = st.secrets.get("CLOUDFLARE_TURN_KEY_ID", "")
        api_token = st.secrets.get("CLOUDFLARE_TURN_API_TOKEN", "")
    except Exception:
        return
    if key_id and api_token:
        os.environ["CLOUDFLARE_TURN_KEY_ID"] = str(key_id)
        os.environ["CLOUDFLARE_TURN_API_TOKEN"] = str(api_token)


def _browser_camera_callback(monitor: LiveMonitor):
    """Pass browser camera frames into the monitor's bounded inference queue."""
    import av

    def process(frame):
        monitor.submit_frame(frame.to_ndarray(format="bgr24"))
        snapshot = monitor.snapshot()
        jpeg = snapshot.get("frame_jpeg")
        if jpeg:
            annotated = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if annotated is not None:
                return av.VideoFrame.from_ndarray(annotated, format="bgr24")
        return frame

    return process


def _person_result_status(track: dict, current_policy: bool) -> str:
    if not current_policy:
        return "Re-run to assess"
    if track.get("possible_loitering"):
        return "Possible loitering"
    if track.get("action") == "concealing":
        return "Possible concealment"
    if track.get("yolo_class") == "weapon":
        return "Possible weapon nearby"
    if track.get("yolo_class") == "victim":
        return "Possible victim"
    if track.get("yolo_class") == "suspicious-suspect":
        return "Possible suspicious activity"
    if track.get("activity_candidate_label") == "suspicious-suspect":
        return "Unconfirmed suspicious-class cue"
    if track.get("activity_class") == "suspicious-suspect":
        score = track.get("activity_class_confidence")
        score_text = f", {score:.0%}" if score is not None else ""
        return (
            f"YOLO suspicious-class cue ({track.get('activity_class_votes', 0)}/5"
            f"{score_text}; unconfirmed)"
        )
    if track.get("pose_label") == "suspicious":
        return "Pose model estimates suspicious pattern"
    if track.get("pose_candidate_label") == "suspicious":
        return "Pose model candidate (unconfirmed)"
    if track.get("pose_label") == "normal":
        return "Pose model suggests normal activity"
    if track.get("activity_class") == "normal-action":
        return "YOLO model suggests normal-action"
    if track.get("action") == "normal":
        return "Model suggests normal activity"
    if track.get("action_candidate") == "concealing":
        return "Concealing candidate (not confirmed)"
    if track.get("action_candidate") == "normal":
        return "Normal candidate (not confirmed)"
    if track.get("windows", 0) == 0:
        return "Not enough model frames"
    return "Activity unconfirmed"


def _results() -> None:
    _hero(
        "Report",
        "Analysis results",
        "Review model-supported candidates, person-track summaries, and the annotated video.",
    )
    result = st.session_state.get("latest_result")
    if result is None and (OUTPUTS / "latest_result.json").is_file():
        try:
            result = json.loads((OUTPUTS / "latest_result.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            st.error(f"Could not read the latest saved result: {exc}")
            return
    if not result:
        st.info("No results yet. Analyze a video first.")
        return
    current_policy = result.get("review_policy_version") == 8
    if not current_policy:
        st.warning(
            "This saved run predates current per-person and suspicious-class filters. "
            "Rerun the video to see consensus-based assessments."
        )

    review_events = [
        event for event in result.get("events", [])
        if is_review_candidate(event)
    ]
    activity_counts = result.get("activity_counts", {})
    suspicious_boxes = suspicious_class_box_count(activity_counts)
    confidence = result.get("settings", {}).get("confidence")
    if (
        isinstance(confidence, (int, float))
        and not isinstance(confidence, bool)
        and confidence >= 0.8
        and not result.get("activity_counts")
    ):
        st.warning(
            f"No custom YOLO boxes were returned at the {confidence:.0%} confidence "
            "cutoff. This does not mean the scene is normal; try rerunning near 0.5 "
            "if expected detections are missing."
        )

    assessment, assessment_note = video_assessment(
        review_events,
        int(result.get("anomaly_flagged_frames", 0)),
        len(result.get("tracks", [])),
        activity_counts,
    )
    pose_suspicious_calls = sum(
        int(item.get("pose_suspicious_predictions", 0))
        for item in result.get("tracks", [])
    )
    evidence = []
    if suspicious_boxes:
        evidence.append(f"{suspicious_boxes} raw YOLO suspicious-class boxes")
    if result.get("anomaly_samples"):
        evidence.append(
            f"{result.get('anomaly_flagged_frames', 0)}/"
            f"{result.get('anomaly_samples', 0)} anomaly frames"
        )
    if result.get("tracks"):
        evidence.append(f"{pose_suspicious_calls} suspicious pose calls")
    _assessment_banner(assessment, assessment_note, evidence)
    first, second, third = st.columns(3, gap="medium")
    with first:
        _metric("Frames processed", f"{result['frames_processed']:,}", f"{result['fps']:.1f} fps source", "#49d5e8")
    with second:
        _metric("People tracked", len(result["tracks"]), f"{result['person_detections']} person detections", "#9b83ff")
    with third:
        scene = result.get("scene_action", {})
        scene_label = scene.get("action") or (
            f"Candidate: {scene['candidate']}" if scene.get("candidate") else "Collecting"
        )
        scene_note = (
            f"{scene.get('votes', 0)}/5 scene windows · uncalibrated score"
            if scene.get("windows", 0)
            else "20 full-frame samples needed"
        )
        _metric("Scene LSTM", scene_label, scene_note, "#e5a342")
    st.write("")
    video_path = Path(result["output_path"])
    if video_path.is_file():
        st.subheader("Annotated video")
        st.video(video_path)
        st.download_button(
            "Download annotated video",
            data=video_path.read_bytes(),
            file_name=video_path.name,
            mime="video/mp4",
        )
        if not result.get("browser_playable"):
            st.caption("Browser playback may vary. Download to review.")
    else:
        st.warning(f"Annotated video is not available at {video_path}")

    st.subheader("People")
    if result.get("tracks"):
        st.caption(
            "Person numbers appear after three detector-supported frames in a five-frame "
            "window and eight tracked frames; brief low-confidence boxes are omitted. "
            "The LSTM classifies full-frame scene sequences as concealing, loitering, "
            "or normal and is not assigned to individual people. Person status comes "
            "from repeated YOLO and pose model cues plus the dwell rule. These are "
            "limited model estimates, not proof of normality or intent."
        )
        st.dataframe(
            [
                {
                    "Person": f"Person {item.get('display_person_id', item['track_id'])}",
                    "Status": _person_result_status(item, current_policy),
                    "YOLO class consensus": (
                        f"{item['activity_class']} ({item.get('activity_class_votes', 0)}/5, "
                        f"{item['activity_class_confidence']:.0%})"
                        if item.get("activity_class")
                        and item.get("activity_class_confidence") is not None
                        else "No class consensus"
                    ),
                    "Pose estimate": (
                        f"{item['pose_label']} ({item.get('pose_votes', 0)}/5, "
                        f"{item['pose_confidence']:.0%})"
                        if item.get("pose_label")
                        and item.get("pose_confidence") is not None
                        else (
                            f"Candidate: {item['pose_candidate_label']} "
                            f"({item.get('pose_votes', 0)}/5, {item['pose_confidence']:.0%})"
                            if item.get("pose_candidate_label")
                            and item.get("pose_confidence") is not None
                            else "Not enough pose data"
                        )
                    ),
                    "Pose model calls": (
                        f"{item.get('pose_normal_predictions', 0)} Normal / "
                        f"{item.get('pose_suspicious_predictions', 0)} Suspicious"
                    ),
                    "Action model": (
                        "Scene-level only; not attributed to this person"
                        if result.get("model_info", {}).get("temporal_scope")
                        else (
                        f"{item.get('action')} ({item.get('action_consensus_confidence'):.0%})"
                        if item.get("action") not in (None, "Not classified", "Not confirmed")
                        and item.get("action_consensus_confidence") is not None
                        else (
                            f"Candidate: {item.get('action_candidate')}"
                            if item.get("action_candidate") not in (None, "—")
                            else "Not enough frames"
                        ))
                    ),
                    "Stationary time": (
                        f"{item.get('loitering_seconds', 0.0):.1f}s"
                        if current_policy
                        else "—"
                    ),
                }
                for item in result["tracks"]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No people tracked in this clip.")

    with st.expander("Raw model details (unverified)", expanded=False):
        st.caption(
            "Frame labels and action scores are model outputs, not confirmed events. "
            "Anomaly scores do not identify an action."
        )
        left, right = st.columns(2, gap="medium")
        with left:
            st.subheader("YOLO frame boxes")
            st.caption(
                f"Detection threshold: {result.get('settings', {}).get('confidence', 'unknown')}. "
                "Counts repeat the same person/object across frames."
            )
            activity_counts = result.get("activity_counts", {})
            if activity_counts:
                st.dataframe(
                    [
                        {
                            "Model label": {
                                "weapon": "Weapon-class box (unverified)",
                                "suspicious-suspect": "Broad suspicion class (unverified)",
                            }.get(label, label),
                            "Frame boxes": amount,
                        }
                        for label, amount in activity_counts.items()
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No model boxes.")
        with right:
            st.subheader("Person model outputs")
            if result.get("tracks"):
                st.dataframe(
                    [
                        {
                            "Track": item["track_id"],
                            "Action status": item.get("action", "Not confirmed"),
                            "Action candidate": item.get("action_candidate", "—"),
                            "Model score": (
                                f"{item['confidence']:.1%}"
                                if item.get("confidence") is not None
                                else "—"
                            ),
                            "Windows": item.get("windows", 0),
                            "Frames": item.get("frames_seen", 0),
                        }
                        for item in result["tracks"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No person tracks.")
        anomaly_mean = result.get("anomaly_score_mean")
        st.caption(
            "Frame anomaly score: "
            + (f"{anomaly_mean:.3f}" if anomaly_mean is not None else "N/A")
            + f" mean; {result.get('anomaly_flagged_frames', 0)} of "
            + f"{result.get('anomaly_samples', 0)} sampled frames flagged. "
            "Uncalibrated; it does not identify a person or action."
        )

    st.subheader("Review candidates")
    if review_events:
        st.dataframe(
            [
                {
                    "Timestamp": f"{event['time_s']:.2f}s",
                    "Signal": event["type"],
                    "Result": describe_event(
                        event["type"],
                        event["label"],
                        event.get("track_id"),
                        event.get("confirmation"),
                    ),
                    "Track": event.get("track_id", "—"),
                    "Confidence": (
                        f"{event['confidence']:.1%}"
                        if event.get("confidence") is not None
                        else "—"
                    ),
                    "Confirmation": event.get("confirmation")
                    or (
                        "Not applied to saved result"
                        if event["type"].startswith("YOLO")
                        else "—"
                    ),
                }
                for event in review_events
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        if result.get("anomaly_flagged_frames", 0) or suspicious_boxes:
            st.info(
                "No behavior candidate passed the strict review criteria. "
                "Unconfirmed YOLO cues and anomaly flags still require human review."
            )
        else:
            st.success("No behavior candidate passed review criteria.")
    if result.get("anomaly_flagged_samples"):
        with st.expander("Frame anomaly samples (not person-attributed)"):
            st.caption(
                "These are uncalibrated frame scores above the configured threshold; "
                "review the video for context."
            )
            st.dataframe(
                [
                    {
                        "Timestamp": f"{item['time_s']:.2f}s",
                        "Frame": item["frame"],
                        "Uncalibrated score": f"{item['score']:.3f}",
                    }
                    for item in result["anomaly_flagged_samples"]
                ],
                use_container_width=True,
                hide_index=True,
            )
    with st.expander("Run details"):
        st.json({"source": result["source"], "models": result["model_info"], "settings": result["settings"]})


def _models() -> None:
    _hero(
        "System",
        "Models",
        "Inspect the local checkpoints powering detection, tracking, action estimates, and anomaly scoring.",
    )
    st.warning(
        "The action checkpoint is limited to concealing, loitering, and normal "
        "shoplifting-related clips. Its training notebook reports only 19 training "
        "and 5 validation sequences; it cannot reliably classify every suspicious "
        "activity in public spaces. It is run on full-frame sequences to match its "
        "training setup; its output is a scene-level cue and is not assigned to a person."
    )
    st.info(
        "The Normal/Suspicious pose model is trained on 934 extracted person samples "
        "(160 Normal and 774 Suspicious) from one source video per class. The notebook "
        "randomly splits frames, so near-duplicate poses can appear in both train and "
        "validation sets. Treat scores as experimental until checked on unseen videos."
    )
    st.warning(
        "The frame anomaly model's 0.5 cutoff is provisional. The supplied normal and "
        "suspicious sample clips produced similar scores in a small spot-check, so use "
        "its output as scene context and review the footage; it cannot classify a person."
    )
    items = registry.checkpoint_info()
    for item in items:
        state = "Available" if item["exists"] else "Missing"
        status_class = "" if item["exists"] else " tag-warn"
        st.markdown(
            f'<div class="panel model-row" style="margin-bottom:10px">'
            f'<div style="display:flex;justify-content:space-between;gap:12px">'
            f'<b>{html.escape(item["name"])}</b>'
            f'<span class="tag{status_class}">{state}</span></div>'
            f'<div style="color:#5e6d80;font-size:13px;margin:6px 0">{html.escape(item["role"])}</div>'
            f'<code>{html.escape(str(item["path"]))}</code>'
            f'<div style="color:#64748b;font-size:11px;margin-top:5px">'
            f'{item["size_mb"]} MB</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("#### Runtime dependencies")
    st.dataframe(
        [
            {"Package": name, "Installed": "Yes" if installed else "No"}
            for name, installed in _runtime_dependencies().items()
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("#### Runtime requirements")
    st.code("Python 3.11 or 3.12 recommended · pip install -r requirements.txt")
def main() -> None:
    for directory in (UPLOADS, VIDEOS, RESULTS):
        directory.mkdir(parents=True, exist_ok=True)
    page = _sidebar()
    live_monitor = st.session_state.get("live_monitor")
    if page != "Live monitor" and live_monitor is not None:
        if live_monitor.snapshot().get("running"):
            live_monitor.stop()
    if page == "Overview":
        _overview()
    elif page == "Live monitor":
        _live_monitor()
    elif page == "Analyze video":
        _analyze()
    elif page == "Results":
        _results()
    elif page == "Models":
        _models()


if __name__ == "__main__":
    main()
