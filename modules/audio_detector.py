"""Audio deepfake detection pipeline combining AI inference and acoustic analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import DEFAULT_AUDIO_MODEL
from models.audio_model import AudioModelInference, run_audio_model_inference
from models.model_manager import ModelManager, get_model_manager
from modules.feature_extractor import AudioFeatures, extract_audio_features
from modules.file_validator import ValidationResult, validate_uploaded_bytes
from utils.helpers import generate_analysis_id, sanitize_error_message, utc_now_iso
from utils.preprocessing import load_audio_safe, secure_temp_media_file


@dataclass
class AudioAnalysisResult:
    """Complete structured output from the Audio Deepfake Detection module."""

    analysis_id: str
    timestamp_utc: str
    file_name: str
    file_size_bytes: int
    sha256: str
    status: str  # "completed", "fallback_only", "failed"
    model_id: str
    model_name: str
    model_license: str
    device_used: str
    sample_rate_original: int
    sample_rate_processed: int
    channels_original: int
    duration_sec: float
    backend_used: str
    features: AudioFeatures | None
    model_inference: AudioModelInference | None
    detected_indicators: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    error_message: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize non-bulky metadata and metrics for storage and reporting."""
        inf = self.model_inference
        feat = self.features
        return {
            "analysis_id": self.analysis_id,
            "timestamp_utc": self.timestamp_utc,
            "file_name": self.file_name,
            "file_size_bytes": self.file_size_bytes,
            "sha256": self.sha256,
            "status": self.status,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "model_license": self.model_license,
            "device_used": self.device_used,
            "sample_rate_original": self.sample_rate_original,
            "sample_rate_processed": self.sample_rate_processed,
            "channels_original": self.channels_original,
            "duration_sec": self.duration_sec,
            "backend_used": self.backend_used,
            "model_available": bool(inf and inf.available),
            "mean_fake_prob": inf.mean_fake_prob if inf else None,
            "max_fake_prob": inf.max_fake_prob if inf else None,
            "std_fake_prob": inf.std_fake_prob if inf else None,
            "mean_entropy": inf.mean_entropy if inf else None,
            "model_prediction": inf.predicted_label if inf else None,
            "window_predictions": [
                {
                    "window_index": w.window_index,
                    "start_sec": w.start_sec,
                    "end_sec": w.end_sec,
                    "fake_probability": w.fake_probability,
                    "real_probability": w.real_probability,
                    "predicted_label": w.predicted_label,
                    "entropy": w.entropy,
                }
                for w in (inf.window_predictions if inf else [])
            ],
            "acoustic_summary": (
                {
                    "spectral_centroid_mean": feat.spectral_centroid_mean,
                    "spectral_flatness_mean": feat.spectral_flatness_mean,
                    "zcr_mean": feat.zcr_mean,
                    "rms_mean": feat.rms_mean,
                    "f0_mean_hz": feat.f0_mean_hz,
                    "f0_std_hz": feat.f0_std_hz,
                    "voiced_ratio": feat.voiced_ratio,
                    "speech_intervals": feat.speech_intervals,
                    "temporal_flux_spikes": feat.temporal_flux_spikes,
                }
                if feat
                else {}
            ),
            "detected_indicators": self.detected_indicators,
            "limitations": self.limitations,
            "error_message": self.error_message,
        }


def analyze_audio_bytes(
    filename: str,
    data: bytes,
    model_id: str = DEFAULT_AUDIO_MODEL,
    force_cpu: bool = False,
    run_ai_model: bool = True,
    model_manager: ModelManager | None = None,
    analysis_id: str | None = None,
) -> AudioAnalysisResult:
    """Validate, decode, extract acoustic features, and run AI deepfake inference."""
    aid = analysis_id or generate_analysis_id()
    ts = utc_now_iso()
    validation: ValidationResult = validate_uploaded_bytes(
        filename=filename, data=data, expected_kind="audio"
    )
    if not validation.is_valid:
        return AudioAnalysisResult(
            analysis_id=aid,
            timestamp_utc=ts,
            file_name=validation.sanitized_name,
            file_size_bytes=validation.size_bytes,
            sha256=validation.sha256 or "",
            status="failed",
            model_id=model_id,
            model_name=model_id,
            model_license="Unknown",
            device_used="none",
            sample_rate_original=0,
            sample_rate_processed=0,
            channels_original=0,
            duration_sec=0.0,
            backend_used="none",
            features=None,
            model_inference=None,
            error_message=validation.error_message,
        )

    with secure_temp_media_file(data, validation.extension) as temp_path:
        return analyze_audio_file_path(
            file_path=temp_path,
            display_name=validation.sanitized_name,
            file_size_bytes=validation.size_bytes,
            sha256=validation.sha256 or "",
            model_id=model_id,
            force_cpu=force_cpu,
            run_ai_model=run_ai_model,
            model_manager=model_manager,
            analysis_id=aid,
            timestamp_utc=ts,
            extra_warnings=validation.warnings,
        )


def analyze_audio_file_path(
    *,
    file_path: Path,
    display_name: str,
    file_size_bytes: int,
    sha256: str,
    model_id: str = DEFAULT_AUDIO_MODEL,
    force_cpu: bool = False,
    run_ai_model: bool = True,
    model_manager: ModelManager | None = None,
    analysis_id: str | None = None,
    timestamp_utc: str | None = None,
    extra_warnings: list[str] | None = None,
) -> AudioAnalysisResult:
    """Run the full audio pipeline on a decoded file on disk (used for audio & video tracks)."""
    aid = analysis_id or generate_analysis_id()
    ts = timestamp_utc or utc_now_iso()
    mgr = model_manager or get_model_manager()

    from config import AUDIO_MODEL_CATALOG

    meta = AUDIO_MODEL_CATALOG.get(model_id, {})
    model_name = meta.get("display_name", model_id)
    model_license = meta.get("license", "Unknown")

    try:
        loaded = load_audio_safe(file_path)
    except Exception as exc:
        return AudioAnalysisResult(
            analysis_id=aid,
            timestamp_utc=ts,
            file_name=display_name,
            file_size_bytes=file_size_bytes,
            sha256=sha256,
            status="failed",
            model_id=model_id,
            model_name=model_name,
            model_license=model_license,
            device_used="none",
            sample_rate_original=0,
            sample_rate_processed=0,
            channels_original=0,
            duration_sec=0.0,
            backend_used="none",
            features=None,
            model_inference=None,
            error_message=sanitize_error_message(exc),
        )

    features = extract_audio_features(loaded.samples, loaded.sample_rate)
    indicators = list(features.indicators)
    limitations: list[str] = list(extra_warnings or []) + list(loaded.warnings)
    limitations.append(
        "Acoustic anomalies alone (e.g., spectral flatness or low pitch variance) are "
        "descriptive indicators, not proof of synthetic voice generation."
    )
    if meta.get("notes"):
        limitations.append(meta["notes"])

    if loaded.duration_sec < 1.5:
        limitations.append(
            f"Short audio duration ({loaded.duration_sec:.2f}s) reduces reliability for transformer-based voice detectors."
        )

    inference: AudioModelInference | None = None
    device_used = "cpu"
    status = "fallback_only"

    if run_ai_model:
        bundle, load_err = mgr.load_audio_model(model_id, force_cpu=force_cpu)
        if bundle is not None:
            inference = run_audio_model_inference(
                bundle, loaded.samples, loaded.sample_rate
            )
            device_used = bundle.device
            if inference.available and inference.mean_fake_prob is not None:
                status = "completed"
                if inference.mean_fake_prob >= 0.70:
                    indicators.insert(
                        0,
                        f"AI detector ({model_name}) scored mean synthetic speech probability at {inference.mean_fake_prob:.1%}.",
                    )
                elif inference.mean_fake_prob <= 0.30:
                    indicators.insert(
                        0,
                        f"AI detector ({model_name}) scored mean synthetic speech probability low ({inference.mean_fake_prob:.1%}).",
                    )
                else:
                    indicators.insert(
                        0,
                        f"AI detector ({model_name}) produced borderline probability ({inference.mean_fake_prob:.1%}).",
                    )
                if (inference.std_fake_prob or 0.0) >= 0.18:
                    indicators.append(
                        f"High inter-window prediction variance (std = {inference.std_fake_prob:.2f}) across audio segments."
                    )
            else:
                limitations.append(
                    f"AI model inference failed; acoustic fallback indicators provided. ({inference.error_message})"
                )
        else:
            limitations.append(
                f"AI model could not be loaded ({load_err}). Showing measurable acoustic analysis fallback only."
            )
    else:
        limitations.append("AI model inference was disabled by configuration; acoustic analysis only.")

    limitations.append(
        "Model probabilities are uncalibrated raw softmax scores on the training domain and should not be treated as calibrated real-world odds."
    )

    return AudioAnalysisResult(
        analysis_id=aid,
        timestamp_utc=ts,
        file_name=display_name,
        file_size_bytes=file_size_bytes,
        sha256=sha256,
        status=status,
        model_id=model_id,
        model_name=model_name,
        model_license=model_license,
        device_used=device_used,
        sample_rate_original=loaded.original_sample_rate,
        sample_rate_processed=loaded.sample_rate,
        channels_original=loaded.original_channels,
        duration_sec=loaded.duration_sec,
        backend_used=loaded.backend_used,
        features=features,
        model_inference=inference,
        detected_indicators=indicators,
        limitations=limitations,
    )
