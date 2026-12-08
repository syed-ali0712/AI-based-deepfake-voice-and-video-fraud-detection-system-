"""Centralized configuration for TRUTHGUARD AI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

APP_NAME = "TRUTHGUARD AI"
APP_SUBTITLE = "AI-Based Deepfake Voice and Video Fraud Detection System"
APP_VERSION = "1.0.0"

IS_VERCEL = bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path("/tmp/truthguard_data") if IS_VERCEL else (BASE_DIR / "data")
DB_PATH = DATA_DIR / "truthguard_history.db"
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = DATA_DIR / "models"
OPT_IN_MEDIA_DIR = DATA_DIR / "retained_media"

# Ensure base runtime directories exist safely (only writable paths on Vercel)
for _dir in (DATA_DIR, MODELS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
if not IS_VERCEL:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Security & File Validation Limits
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

MAX_AUDIO_SIZE_BYTES = 4 * 1024 * 1024 if IS_VERCEL else (50 * 1024 * 1024)
MAX_VIDEO_SIZE_BYTES = 4 * 1024 * 1024 if IS_VERCEL else (200 * 1024 * 1024)
MIN_FILE_SIZE_BYTES = 64

MIN_AUDIO_DURATION_SEC = 0.5
MAX_AUDIO_DURATION_SEC = 600.0
MIN_VIDEO_DURATION_SEC = 0.5
MAX_VIDEO_DURATION_SEC = 600.0

# Audio Analysis Parameters
TARGET_AUDIO_SR = 16000
AUDIO_WINDOW_SEC = 5.0
AUDIO_HOP_SEC = 2.5
MAX_AUDIO_WINDOWS = 24

# Video Analysis Parameters
DEFAULT_SAMPLE_INTERVAL_SEC = 0.5
MIN_SAMPLE_INTERVAL_SEC = 0.1
MAX_SAMPLE_INTERVAL_SEC = 5.0
DEFAULT_MAX_FRAMES = 32
HARD_MAX_FRAMES = 90
FACE_CROP_SIZE = 224
FACE_CROP_MARGIN = 0.25

# MediaPipe Face Landmarker official model URL (Apache-2.0)
FACE_LANDMARKER_TASK_FILENAME = "face_landmarker.task"
FACE_LANDMARKER_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Verified Pretrained Hugging Face Model Catalog
AUDIO_MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "MelodyMachine/Deepfake-audio-detection-V2": {
        "display_name": "Wav2Vec2 Deepfake Audio V2 (MelodyMachine)",
        "architecture": "Wav2Vec2ForSequenceClassification (wav2vec2-base)",
        "license": "Apache-2.0",
        "params": "~94.6M",
        "sample_rate": 16000,
        "notes": (
            "Fine-tuned Wav2Vec2 binary classifier (fake vs real). Trained on specific "
            "speech datasets; susceptible to domain shift under heavy compression or noise."
        ),
    },
    "Hemgg/Deepfake-audio-detection": {
        "display_name": "Wav2Vec2 Deepfake Audio (Hemgg)",
        "architecture": "Wav2Vec2ForSequenceClassification (wav2vec2-base)",
        "license": "Apache-2.0",
        "params": "~94.6M",
        "sample_rate": 16000,
        "notes": (
            "Fine-tuned on multi-ethnic English 16 kHz speech. Secondary comparison model; "
            "performance may vary on non-English or noisy audio."
        ),
    },
    "garystafford/wav2vec2-deepfake-voice-detector": {
        "display_name": "Wav2Vec2 XLS-R Voice Detector (garystafford)",
        "architecture": "Wav2Vec2ForSequenceClassification (wav2vec2-large-xlsr-53)",
        "license": "Apache-2.0",
        "params": "~315.7M",
        "sample_rate": 16000,
        "notes": (
            "Larger multilingual XLS-R backbone (~1.26 GB download) fine-tuned against "
            "modern TTS systems. Requires more RAM/VRAM."
        ),
    },
}

VIDEO_MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "prithivMLmods/Deep-Fake-Detector-v2-Model": {
        "display_name": "ViT Deep-Fake Detector v2 (prithivMLmods)",
        "architecture": "ViTForImageClassification (vit-base-patch16-224-in21k)",
        "license": "Apache-2.0",
        "params": "~85.8M",
        "input_size": 224,
        "notes": (
            "Frame-level 224x224 RGB image classifier (Realism vs Deepfake) applied to "
            "cropped face regions. Does not model inter-frame temporal dynamics directly."
        ),
    },
    "dima806/deepfake_vs_real_image_detection": {
        "display_name": "ViT Deepfake vs Real (dima806)",
        "architecture": "ViTForImageClassification (vit-base-patch16-224-in21k)",
        "license": "Apache-2.0",
        "params": "~85.8M",
        "input_size": 224,
        "notes": (
            "Secondary ViT classifier. Model card explicitly notes potential concept drift "
            "on newer generative media; intended for comparative corroboration."
        ),
    },
}

DEFAULT_AUDIO_MODEL = "MelodyMachine/Deepfake-audio-detection-V2"
DEFAULT_VIDEO_MODEL = "prithivMLmods/Deep-Fake-Detector-v2-Model"

# Standardized Fusion Outcomes (Three permitted categories)
OUTCOME_MANIPULATED = "Potentially manipulated"
OUTCOME_AUTHENTIC_INDICATORS = "No strong manipulation indicators detected"
OUTCOME_INCONCLUSIVE = "Inconclusive"

# Privacy Policy Default
STORE_MEDIA_BY_DEFAULT = False

LEGAL_DISCLAIMER = (
    "Automated forensic analysis by TRUTHGUARD AI is an investigative decision-support aid "
    "and NOT a legally conclusive determination of media authenticity or manipulation. "
    "Pretrained models can exhibit false positives and false negatives under compression, "
    "background noise, lighting shifts, or unseen synthetic generators."
)
