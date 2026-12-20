# 🛡️ SENTINEL AI
### Intelligent Suspicious Activity Detection & Monitoring System

**See the unusual. Understand the activity. Keep humans in control.**

SENTINEL AI is an AI-powered video surveillance and suspicious activity analysis system designed to identify unusual human activities in public environments using computer vision, object detection, temporal activity recognition, and anomaly detection.

The platform aims to transform traditional video monitoring into an intelligent, evidence-driven system that helps operators identify potentially unusual situations and prioritize them for human review.

---

## 🚀 Project Overview

Traditional video surveillance requires continuous human attention, making it difficult to identify unusual activities across large amounts of footage.

SENTINEL AI aims to address this challenge by combining multiple AI-driven analysis techniques to process video footage, detect people, analyze movement patterns, identify potential anomalies, and generate review candidates.

The system is designed around one important principle:

**AI assists human decision-making; it does not replace it.**

## ✨ Key Features

- **Person Detection:** Computer vision-based detection and localization of people in video footage.
- **Object Tracking:** Temporary tracking IDs to associate observations across video frames.
- **Activity Recognition:** Analysis of human movement and posture patterns.
- **Temporal Analysis:** Examination of activity sequences over time rather than relying exclusively on individual frames.
- **Anomaly Detection:** Identification of unusual patterns that may require additional attention.
- **Suspicious Activity Assessment:** Combining available evidence to generate potential review candidates.
- **Video Annotation:** Visualizing detection results, tracking information, timestamps, and analysis outputs.
- **Alert Management:** Organizing potential events for human review.
- **Monitoring Dashboard:** Providing visibility into video processing, system status, and analysis results.

## 🧠 AI Pipeline

The intended analysis workflow:

```text
       VIDEO INPUT
            |
            v
     VIDEO PROCESSING
            |
            v
      PERSON DETECTION
            |
            v
      OBJECT TRACKING
            |
            v
   MOVEMENT & POSTURE ANALYSIS
            |
            v
     TEMPORAL ANALYSIS
            |
            v
      ANOMALY DETECTION
            |
            v
    EVIDENCE-BASED FUSION
            |
            v
     REVIEW CANDIDATE
            |
            v
       HUMAN REVIEW
            |
            v
    REVIEW OUTCOME
```

Individual pipeline components may have different implementation and validation readiness. The diagram represents the intended architecture, not a claim that every stage is fully operational.

## 🖥️ Dashboard

SENTINEL AI includes a multi-section monitoring interface designed to provide visibility into the system.

| Section | Purpose |
|---|---|
| COMMAND CENTER | Overall system overview |
| LIVE DETECTION | Video analysis and detection visualization |
| INTELLIGENCE | Activity and anomaly insights |
| ALERT MANAGEMENT | Potential event review |
| SYSTEM MONITORING | Processing and system health |
| DEVELOPMENT STATUS | Implementation and readiness information |

## 🔍 Detection and Analysis

The system is designed to examine different types of visual and temporal information, including:

- Human movement patterns.
- Changes in body posture.
- Standing, bending, crouching, and falling-related movements.
- Unusual movement sequences.
- Temporary tracking continuity.
- Potentially anomalous activity patterns.

Anomaly scores, detection confidence, and activity-classification confidence are treated as separate measurements.

A high anomaly score alone does not establish suspicious activity.

## 🔐 Safety & Responsible AI

SENTINEL AI follows a human-in-the-loop approach.

The project is designed with the following restrictions:

- No facial recognition.
- No demographic profiling.
- No permanent identity assignment.
- No criminal-intent inference.
- No automatic incident confirmation.
- No treating unidentified objects as confirmed weapons.
- Human review is required for potential incidents.
- Uncertain or insufficient evidence must remain explicitly uncertain.

## 🛠️ Technology

The project uses an AI and software engineering architecture involving:

- Python
- Computer Vision
- Object Detection
- Object Tracking
- Temporal Activity Recognition
- Anomaly Detection
- FastAPI
- Streamlit
- React
- Video Processing
- REST APIs

Specific model availability and integration depend on verified licensing, provenance, and implementation readiness.

## 📊 Project Status

SENTINEL AI is under active development.

The project includes video-processing functionality, visual detection outputs, analysis components, and monitoring interfaces. Individual AI components still require independent testing and validation before they can be considered production-ready.

| Component | Status |
|---|---|
| Video processing | Implemented; validation ongoing |
| Person detection | Under validation |
| Object tracking | Under improvement |
| Temporal recognition | Under development and validation |
| Anomaly detection | Under validation |
| Evidence fusion | Under validation |
| Human review | Implemented; validation ongoing |
| Dashboard | Under development |
| Production readiness | Not yet established |

## ⚙️ Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd SENTINEL-AI
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies using the project's dependency manifest:

```bash
pip install -r requirements.txt
```

Configure the required environment variables and model dependencies according to the project configuration.

Run the application using the project's configured entry points.

**Note:** Actual startup commands and model requirements may differ depending on the selected application entry point and installed dependencies.

## 🧪 Testing

Testing is an important part of the development process.

The project uses automated tests and video-based validation to evaluate:

- Detection accuracy.
- Bounding-box coordinate correctness.
- Tracking continuity.
- Temporal consistency.
- Missing observations.
- Anomaly assessment.
- Alert generation.
- API behavior.
- Video annotation output.

Only executed tests and verified results should be reported as passing.

## 🗺️ Future Improvements

- More reliable person detection and localization.
- Improved tracking continuity.
- Better posture and fall recognition.
- Reduced false-positive alerts.
- Improved temporal activity understanding.
- More explainable anomaly assessments.
- Enhanced video annotation and visualization.
- Comprehensive real-world performance evaluation.

## ⚖️ License

**License: `LicenseRef-Proprietary`**

This project is proprietary. No permission to redistribute, modify, deploy, or commercially use the project is granted without explicit authorization.

Model weights, datasets, third-party dependencies, and external implementations remain subject to their respective licenses and usage restrictions.

## 👨‍💻 Project

**SENTINEL AI — Intelligent Suspicious Activity Detection & Monitoring System**

Developed as an AI-powered computer vision and software engineering project focused on intelligent video analysis, anomaly identification, and human-assisted monitoring.

---

*Building smarter monitoring systems through responsible AI, computer vision, and human oversight.*
