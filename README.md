# Sentinel AI — Suspicious Activity Detection

Local public-space video-monitoring dashboard combining the models supplied with this
project and its related YOLOv8/LSTM project. The Streamlit interface supports live USB
webcam monitoring, video upload for testing/review, annotated-video playback/download,
per-person summaries, flagged timestamps, and a persistent local run history. The
dashboard uses a responsive light-blue theme with subtle gradients, elevated cards,
and a clear visual pipeline.

## What the models do

1. **Custom YOLO detector** (`best.pt`) predicts the model's trained frame labels:
   `normal-action`, `suspicious-suspect`, `victim`, and `weapon`.
   These labels are model guesses, not confirmation of a person's intent or of a real weapon.
   Repeated `suspicious-suspect` boxes at 3 of 5 frames and 65% mean score are shown as
   **unconfirmed** amber cues; the stricter review label still requires 4 of 5 frames and
   85%. A weapon candidate requires at least 4 of 5 frames and an 80% mean score. All
   remain unverified review cues. Raw per-frame counts can repeat the same person.
2. **YOLO person tracker + YOLO11 pose model + XGBoost pose classifier** track people
   and estimate `normal` or `suspicious` from each person's 17 keypoints. Person boxes
   require at least three detector-supported frames in a five-frame window and eight
   tracked frames before receiving a displayed person number. Pose
   predictions are sampled every three frames and need repeated agreement before they
   affect a person's label. The pose model is a limited estimate and was trained on
   samples from one source video per class; its random frame split does not establish
   accuracy on new cameras or scenes.
3. **CNN + LSTM scene model** classifies 20 full-frame sequences as `concealing`,
   `loitering`, or `normal`. It now receives full-frame input matching its training
   pipeline. It does not identify which person performed an action, so it contributes
   only a scene-level review cue. The shoplifting-focused notebook reports 19 training
   and 5 validation sequences; broad accuracy cannot be expected. LSTM `loitering`
   outputs are not treated as loitering events.
4. **Frame anomaly model** (`abnormalevent.h5`) scores sampled 64×64 grayscale frames.
   It now runs at the configured sampling stride, and its uncalibrated score is shown
   separately from person activity because it does not identify a person or action.
   The current 0.5 review cutoff is provisional: supplied normal and suspicious sample
   clips produced similar scores in a small spot-check, so the model needs labeled,
   held-out validation before its threshold can be trusted.
5. **Track dwell rule** reports possible loitering when a person remains within 2.5% of
   the frame diagonal for the configured duration (30 seconds by default). This is an
   image-space heuristic for a mostly stationary camera; it can also flag someone
   waiting, so review the footage before drawing conclusions.

All active model checkpoints are included under `models/checkpoints/`, so a fresh clone
has the files required by the app. Set `SENTINEL_LSTM_DIR` or `SENTINEL_POSE_DIR` only
when you want to load those model files from another folder.

## Model files and attribution

The bundled checkpoints are `yolov8n.pt`, `yolo11s-pose.pt`,
`action_recognition_model.h5`, `action_classes.txt`, and `trained_model.json`. The custom
activity detector `best.pt` and frame anomaly model `abnormalevent.h5` are at the project
root. The custom detector was trained using a Roboflow dataset attributed to its provider
under CC BY 4.0; see `README.roboflow.txt` and `README.dataset.txt` for the supplied
dataset attribution. Check the licenses and redistribution terms that apply to each
checkpoint before redistributing this repository.

Ultralytics code and models are provided under AGPL-3.0 by default; Ultralytics describes
Enterprise licensing for projects that cannot comply with AGPL terms:
[Ultralytics licensing](https://www.ultralytics.com/license). This repository does not
include a separate license grant for third-party checkpoint authors.

Model results are review signals, not proof of wrongdoing. Weapon-class predictions can
still be false positives even after temporal and score filtering. The LSTM classes are
shoplifting-related, and the frame anomaly model makes a per-frame prediction without
naming an action; neither is a general-purpose violence or threat detector. Review
flagged footage with a human.

## Run locally

Python 3.12 is recommended for the supplied TensorFlow/Keras model checkpoints.

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit.
On Windows, `run_app.bat` starts the app using `.venv312`.

- Select **Live monitor** and choose **Browser camera** for a phone, laptop browser, or
  hosted app. Grant the browser camera permission, then start the camera in the WebRTC
  control. This mode sends frames from the browser to the server for local model inference;
  it works over HTTPS and may need TURN relay credentials on restrictive networks. Choose
  **USB camera on this computer** only when Streamlit and the camera run on the same machine.
  A cloud server cannot open a USB camera attached to your personal laptop or phone.
- The live page displays the annotated feed, visible people, model signals, and recent alert
  timestamps. Each tracked person gets a stable `Person 1`, `Person 2`, etc. label on the
  bounding box. Unclassified tracks show `CHECKING`; normal labels require model support,
  and repeated suspicious signals show a red review cue. Set the loiter review duration to
  match the site and stop monitoring when finished.
- Select **Analyze video** to upload an MP4/AVI/MOV/MKV clip for testing or review.

The first run loads the model checkpoints and can take longer. The default upload limit is
512 MB. Uploaded videos and browser camera frames are processed by the machine hosting
Streamlit; do not send footage to a host you do not trust.

For Streamlit Community Cloud, deploy `app.py` from the `main` branch and select Python
3.12 in Advanced settings. The browser-camera mode uses WebRTC; the component documents a
TURN relay as necessary in some Community Cloud networks. If browser streaming fails, add
Cloudflare TURN credentials in the app's Streamlit Secrets (never commit these values):

```toml
CLOUDFLARE_TURN_KEY_ID = "your-key-id"
CLOUDFLARE_TURN_API_TOKEN = "your-api-token"
```

## Local data

Uploaded clips, annotated outputs, JSON reports, and analysis history are written under
`outputs/`. This folder is git-ignored and can contain sensitive surveillance footage;
manage or remove it according to your organization's retention policy.

## Troubleshooting

- **Missing LSTM files:** confirm `yolov8n.pt`, `action_recognition_model.h5`, and
  `action_classes.txt` exist under `models/checkpoints/`, or set `SENTINEL_LSTM_DIR`.
- **USB camera cannot open on a hosted app:** select **Browser camera**. USB camera index
  access is available only when Sentinel AI runs on the same computer as the camera.
- **Browser camera will not connect:** allow camera permission, use the HTTPS app URL, and
  configure the optional Cloudflare TURN secrets above if the hosting network blocks WebRTC.
- **Model load errors:** check the checkpoint path and install the dependencies in
  `requirements.txt` using a supported Python version.
- **Not classified:** a person must be tracked for at least 20 frames before the LSTM
  produces its first action prediction.
- **Browser video playback:** H.264 conversion uses `imageio-ffmpeg`; if conversion
  is unavailable, the MP4V output can still be downloaded and played locally.
