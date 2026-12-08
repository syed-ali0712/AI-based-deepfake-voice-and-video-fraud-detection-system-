"""Hardware detection, lazy loading, and lifecycle management for AI models."""

from __future__ import annotations

import os
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import (
    AUDIO_MODEL_CATALOG,
    FACE_LANDMARKER_TASK_FILENAME,
    FACE_LANDMARKER_TASK_URL,
    IS_VERCEL,
    MODELS_DIR,
    VIDEO_MODEL_CATALOG,
)
from utils.helpers import sanitize_error_message


@dataclass(frozen=True)
class HardwareProfile:
    """Detected compute hardware status."""

    device: str
    cuda_available: bool
    cuda_verified: bool
    gpu_name: str | None
    torch_version: str
    notes: str


@dataclass
class LoadedModelBundle:
    """Container for a loaded Hugging Face processor + model pair."""

    model_id: str
    modality: str
    processor: Any
    model: Any
    device: str
    id2label: dict[int, str]
    metadata: dict[str, Any]


class ModelManager:
    """Thread-safe lazy loader and cache for pretrained models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[str, LoadedModelBundle] = {}
        self._hardware: HardwareProfile | None = None

    def get_hardware_profile(self, force_cpu: bool = False) -> HardwareProfile:
        """Inspect PyTorch CPU/CUDA availability and verify CUDA kernel execution."""
        try:
            import torch
        except ImportError:
            hf_set = bool(os.environ.get("HF_TOKEN"))
            return HardwareProfile(
                device="hf_inference_api" if hf_set else "serverless_fallback",
                cuda_available=False,
                cuda_verified=False,
                gpu_name=None,
                torch_version="not-installed (serverless)",
                notes=(
                    "Serverless runtime without local PyTorch; using Hugging Face Inference API (HF_TOKEN detected)."
                    if hf_set
                    else "Serverless runtime without local PyTorch; set HF_TOKEN for remote AI inference or use signal-level analysis."
                ),
            )

        if force_cpu:
            return HardwareProfile(
                device="cpu",
                cuda_available=bool(torch.cuda.is_available()),
                cuda_verified=False,
                gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                torch_version=torch.__version__,
                notes="CPU execution explicitly selected by user.",
            )

        if self._hardware is not None:
            return self._hardware

        cuda_avail = bool(torch.cuda.is_available())
        gpu_name = None
        cuda_verified = False
        device = "cpu"
        notes = "Running on CPU."

        if cuda_avail:
            try:
                gpu_name = torch.cuda.get_device_name(0)
                # Verify an actual CUDA tensor kernel executes (catches sm_120 mismatch early)
                probe = torch.ones((2, 2), device="cuda") * 2.0
                _ = float(probe.sum().item())
                cuda_verified = True
                device = "cuda"
                notes = f"Verified CUDA acceleration on {gpu_name} (CUDA {torch.version.cuda})."
            except Exception as exc:
                cuda_verified = False
                device = "cpu"
                notes = (
                    f"CUDA device detected ({gpu_name}), but kernel execution failed "
                    f"({sanitize_error_message(exc)}). Falling back safely to CPU."
                )

        self._hardware = HardwareProfile(
            device=device,
            cuda_available=cuda_avail,
            cuda_verified=cuda_verified,
            gpu_name=gpu_name,
            torch_version=torch.__version__,
            notes=notes,
        )
        return self._hardware

    def load_audio_model(
        self, model_id: str, force_cpu: bool = False
    ) -> tuple[LoadedModelBundle | None, str | None]:
        """Lazy-load a Hugging Face audio classification model."""
        if model_id not in AUDIO_MODEL_CATALOG:
            return None, f"Unknown audio model ID: {model_id}"

        hw = self.get_hardware_profile(force_cpu=force_cpu)
        cache_key = f"audio::{model_id}::{hw.device}"

        with self._lock:
            if cache_key in self._cache:
                return self._cache[cache_key], None

            try:
                from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
                import torch  # noqa: F401

                processor = AutoFeatureExtractor.from_pretrained(model_id)
                model = AutoModelForAudioClassification.from_pretrained(model_id)
                model.to(hw.device)
                model.eval()

                raw_id2label = getattr(model.config, "id2label", {}) or {}
                id2label = {int(k): str(v) for k, v in raw_id2label.items()}

                bundle = LoadedModelBundle(
                    model_id=model_id,
                    modality="audio",
                    processor=processor,
                    model=model,
                    device=hw.device,
                    id2label=id2label,
                    metadata=AUDIO_MODEL_CATALOG[model_id],
                )
                self._cache[cache_key] = bundle
                return bundle, None
            except ImportError:
                if os.environ.get("HF_TOKEN"):
                    bundle = LoadedModelBundle(
                        model_id=model_id,
                        modality="audio",
                        processor=None,
                        model=None,
                        device="hf_inference_api",
                        id2label={0: "fake", 1: "real"},
                        metadata=AUDIO_MODEL_CATALOG[model_id],
                    )
                    return bundle, None
                return None, (
                    "Local PyTorch/Transformers not installed in this serverless runtime and HF_TOKEN is not set."
                )
            except Exception as exc:
                return None, (
                    f"Failed to load audio model '{model_id}': "
                    f"{sanitize_error_message(exc)}"
                )

    def load_video_model(
        self, model_id: str, force_cpu: bool = False
    ) -> tuple[LoadedModelBundle | None, str | None]:
        """Lazy-load a Hugging Face ViT image classification model for face crops."""
        if model_id not in VIDEO_MODEL_CATALOG:
            return None, f"Unknown video model ID: {model_id}"

        hw = self.get_hardware_profile(force_cpu=force_cpu)
        cache_key = f"video::{model_id}::{hw.device}"

        with self._lock:
            if cache_key in self._cache:
                return self._cache[cache_key], None

            try:
                from transformers import AutoImageProcessor, AutoModelForImageClassification
                import torch  # noqa: F401

                processor = AutoImageProcessor.from_pretrained(model_id)
                model = AutoModelForImageClassification.from_pretrained(model_id)
                model.to(hw.device)
                model.eval()

                raw_id2label = getattr(model.config, "id2label", {}) or {}
                id2label = {int(k): str(v) for k, v in raw_id2label.items()}

                bundle = LoadedModelBundle(
                    model_id=model_id,
                    modality="video",
                    processor=processor,
                    model=model,
                    device=hw.device,
                    id2label=id2label,
                    metadata=VIDEO_MODEL_CATALOG[model_id],
                )
                self._cache[cache_key] = bundle
                return bundle, None
            except ImportError:
                if os.environ.get("HF_TOKEN"):
                    bundle = LoadedModelBundle(
                        model_id=model_id,
                        modality="video",
                        processor=None,
                        model=None,
                        device="hf_inference_api",
                        id2label={0: "Realism", 1: "Deepfake"},
                        metadata=VIDEO_MODEL_CATALOG[model_id],
                    )
                    return bundle, None
                return None, (
                    "Local PyTorch/Transformers not installed in this serverless runtime and HF_TOKEN is not set."
                )
            except Exception as exc:
                return None, (
                    f"Failed to load video model '{model_id}': "
                    f"{sanitize_error_message(exc)}"
                )

    def ensure_face_landmarker_asset(self) -> tuple[Path | None, str | None]:
        """Ensure MediaPipe face_landmarker.task exists locally, downloading if absent."""
        asset_path = MODELS_DIR / FACE_LANDMARKER_TASK_FILENAME
        if asset_path.exists() and asset_path.stat().st_size > 100_000:
            return asset_path, None

        tmp_path = asset_path.with_suffix(".download")
        try:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(
                FACE_LANDMARKER_TASK_URL,
                headers={"User-Agent": "TRUTHGUARD-AI/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if len(data) < 100_000:
                return None, "Downloaded face_landmarker.task bundle appears incomplete."
            tmp_path.write_bytes(data)
            tmp_path.replace(asset_path)
            return asset_path, None
        except Exception as exc:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            return None, (
                f"Could not obtain MediaPipe face_landmarker.task: "
                f"{sanitize_error_message(exc)}"
            )


_GLOBAL_MANAGER: ModelManager | None = None


def get_model_manager() -> ModelManager:
    """Return a singleton ModelManager instance."""
    global _GLOBAL_MANAGER
    if _GLOBAL_MANAGER is None:
        _GLOBAL_MANAGER = ModelManager()
    return _GLOBAL_MANAGER
