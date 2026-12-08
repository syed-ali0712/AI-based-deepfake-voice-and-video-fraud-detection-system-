# TRUTHGUARD AI

**AI-Based Deepfake Voice and Video Fraud Detection System**

TRUTHGUARD AI is a modular, locally runnable cybersecurity forensic platform built with Python, Streamlit, PyTorch, Hugging Face Transformers, Librosa, OpenCV, MediaPipe, Plotly, SQLite, and ReportLab. It helps analysts and students inspect audio and video files for indicators of synthetic speech, facial deepfake manipulation, and experimental audio-video synchronization anomalies—without fabricating certainty or claiming legal proof.

---

## 1. Problem Statement & Objectives

Modern voice cloning and face-manipulation tools make it easy to fabricate fraudulent calls, impersonation videos, and synthetic evidence. Naive detectors often output overconfident binary labels ("100% FAKE" or "100% REAL") without accounting for missing faces, short clips, domain shift, or conflicting audio/video evidence.

**Objectives:**
1. Validate and fingerprint uploaded media safely (`SHA-256` traceability, magic-byte checks, size caps, ephemeral temp cleanup).
2. Analyze audio files using measurable acoustic descriptors + pretrained Wav2Vec2 classifiers.
3. Analyze video files using frame sampling, face detection/cropping, ViT facial classifiers, and frame-level inspection.
4. Provide an explicitly labelled **experimental** audio-video lip-sync alignment check (mouth aperture dynamics vs. speech energy).
5. Combine available evidence through an uncertainty- and conflict-aware **Multimodal Fusion Engine** producing strictly one of:
   - `Potentially manipulated`
   - `No strong manipulation indicators detected`
   - `Inconclusive`
6. Generate downloadable forensic PDF reports and maintain privacy-conscious local SQLite analysis history.

---

## 2. Technology Stack

| Layer | Libraries |
| :--- | :--- |
| **Web Dashboard** | Streamlit, Plotly, Matplotlib |
| **Deep Learning** | PyTorch, Hugging Face `transformers`, `safetensors`, `huggingface-hub` |
| **Audio Processing** | `librosa`, `soundfile`, `av` (PyAV), `scipy` |
| **Video & Face Landmarks** | `opencv-python`, `mediapipe`, `Pillow`, `imageio-ffmpeg` |
| **Data & Persistence** | `numpy`, `pandas`, `sqlite3` |
| **PDF Reporting** | `reportlab` |
| **Automated Testing** | `pytest` |

---

## 3. System Architecture

```text
TRUTHGUARD_AI/
├── app.py                      # Streamlit entry point & 7-page navigation
├── config.py                   # Limits, verified model catalog, standardized outcomes
├── requirements.txt            # Python dependencies
├── pytest.ini                  # Pytest configuration
├── modules/
│   ├── file_validator.py       # Extension, magic-byte, size, & media kind checks
│   ├── feature_extractor.py    # MFCC, Mel, F0, VAD, EAR/MAR, visual sharpness metrics
│   ├── audio_detector.py       # Sliding-window Wav2Vec2 + acoustic indicator pipeline
│   ├── video_detector.py       # Frame sampling, face crops, ViT inference, thumbnails
│   ├── lipsync_detector.py     # EXPERIMENTAL MAR-vs-RMS temporal sync alignment
│   ├── fusion_engine.py        # Uncertainty- & conflict-aware evidence fusion
│   └── report_generator.py     # ReportLab forensic PDF builder
├── models/
│   ├── model_manager.py        # CPU/CUDA verification, lazy loading, caching
│   ├── audio_model.py          # Dynamic id2label Wav2Vec2 inference wrapper
│   └── video_model.py          # MediaPipe/Haar face detection + ViT crop classifier
├── database/
│   ├── database.py             # SQLite schema & connection helper
│   └── history_manager.py      # CRUD, filtering, dashboard stats, opt-in retention
├── utils/
│   ├── hashing.py              # Streaming SHA-256 computation
│   ├── preprocessing.py        # Secure temp files, PyAV/SoundFile decoding, sampling
│   ├── plotting.py             # Plotly interactive charts & Matplotlib PDF figures
│   └── helpers.py              # IDs, formatting, path sanitization
├── ui/
│   ├── styles.py               # Dark navy/charcoal + emerald-green CSS theme
│   ├── common.py               # KPI cards, privacy notice, fusion verdict panel
│   └── pages/                  # Dashboard, Audio, Video, A-V, History, Reports, About
├── tests/                      # Automated unit & integration tests
└── docs/                       # Architecture, methodology, testing, limitations, patent notes
```

---

## 4. Installation & Deployment Modes

### Mode A — Local Full-Stack Mode (PyTorch + Transformers + MediaPipe + Streamlit)
```powershell
cd "C:\Users\Syed Ali\.gemini\antigravity\scratch\TRUTHGUARD_AI"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-local.txt

# Run the Streamlit dashboard locally:
streamlit run streamlit_app.py

# Or run the FastAPI + HTML/JS web app locally:
uvicorn app:app --reload --port 8000
```

*(For optional NVIDIA RTX 50-series `sm_120` GPU acceleration on Windows, install PyTorch with CUDA 12.8+: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128`.)*

### Mode B — Vercel Serverless Mode (`app.py` FastAPI + `public/` Frontend)
- `app.py` exposes the ASGI `FastAPI` application (`app`), serving `public/index.html` and `/api/*` endpoints.
- `requirements.txt` contains lean serverless dependencies (`fastapi`, `librosa`, `soundfile`, `av`, `opencv-python-headless`, `reportlab`, `matplotlib`) to stay within Vercel's Python bundle limits.
- Set `HF_TOKEN` in Vercel **Project Settings -> Environment Variables** to enable remote Hugging Face Inference API predictions for Wav2Vec2 and ViT; without `HF_TOKEN`, the system runs measurable acoustic/visual signal analysis and returns `Inconclusive`.
- On Vercel, runtime storage uses `/tmp` (ephemeral across cold starts) and HTTP upload payloads are capped at 4 MB (`4.5 MB` Vercel platform limit).

---

## 5. Model Setup

Pretrained models are downloaded **lazily on first use** from Hugging Face (cached locally by `huggingface_hub`) and `face_landmarker.task` is downloaded into `data/models/`:

- **Audio Primary:** `MelodyMachine/Deepfake-audio-detection-V2` (Apache-2.0, ~94.6M params)
- **Audio Secondary:** `Hemgg/Deepfake-audio-detection` (Apache-2.0, ~94.6M params)
- **Audio Optional Heavy:** `garystafford/wav2vec2-deepfake-voice-detector` (Apache-2.0, ~315.7M params)
- **Video Primary:** `prithivMLmods/Deep-Fake-Detector-v2-Model` (Apache-2.0, ~85.8M params)
- **Video Secondary:** `dima806/deepfake_vs_real_image_detection` (Apache-2.0, ~85.8M params)

If offline or if a model fails to load, TRUTHGUARD AI reports the failure transparently and falls back to measurable acoustic/visual indicators (returning `Inconclusive` rather than guessing).

---

## 6. Running the Application & Tests

### Launch Local Streamlit Web Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

### Launch Local FastAPI Web App (same UI as Vercel)
```powershell
.\.venv\Scripts\uvicorn.exe app:app --port 8000
```

### Run Automated Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest
```

---

## 7. Known Limitations & Documentation

See detailed academic documentation inside `docs/`:
- [System Architecture](docs/architecture.md)
- [Detection Methodology](docs/methodology.md)
- [Testing & Evaluation](docs/testing.md)
- [Known Limitations](docs/limitations.md)
- [Patent Research & Innovation Notes](docs/patent_research.md)
