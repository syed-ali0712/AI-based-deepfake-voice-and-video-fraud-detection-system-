"""Experimental Audio-Video Lip-Sync & Temporal Alignment Analysis Module.

IMPORTANT: This module implements an EXPERIMENTAL signal-level synchronization
analyzer (MediaPipe mouth aperture dynamics vs. audio speech RMS energy). It is
NOT a validated neural lip-sync deepfake classifier (such as SyncNet) and is
explicitly labelled as experimental across outputs and reports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import TARGET_AUDIO_SR
from models.model_manager import ModelManager, get_model_manager
from models.video_model import FaceRegionDetector
from modules.feature_extractor import _detect_speech_intervals, compute_landmark_metrics
from utils.preprocessing import load_audio_safe, sample_video_frames, extract_video_metadata


@dataclass
class LipSyncAnalysisResult:
    """Structured output for experimental audio-video synchronization analysis."""

    status: str  # "completed", "no_audio", "no_faces", "no_landmarks", "insufficient_data"
    is_experimental: bool
    method_name: str
    audio_duration_sec: float | None
    video_duration_sec: float
    speech_intervals: list[tuple[float, float]]
    mouth_movement_intervals: list[tuple[float, float]]
    timeline_timestamps_sec: list[float]
    audio_envelope_norm: list[float]
    mouth_activity_norm: list[float]
    zero_lag_correlation: float | None
    best_lag_sec: float | None
    best_lag_correlation: float | None
    speech_without_mouth_ratio: float | None
    mouth_without_speech_ratio: float | None
    sync_status_label: str
    confidence_note: str
    indicators: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "is_experimental": self.is_experimental,
            "method_name": self.method_name,
            "audio_duration_sec": self.audio_duration_sec,
            "video_duration_sec": self.video_duration_sec,
            "speech_intervals": self.speech_intervals,
            "mouth_movement_intervals": self.mouth_movement_intervals,
            "zero_lag_correlation": self.zero_lag_correlation,
            "best_lag_sec": self.best_lag_sec,
            "best_lag_correlation": self.best_lag_correlation,
            "speech_without_mouth_ratio": self.speech_without_mouth_ratio,
            "mouth_without_speech_ratio": self.mouth_without_speech_ratio,
            "sync_status_label": self.sync_status_label,
            "confidence_note": self.confidence_note,
            "indicators": self.indicators,
            "limitations": self.limitations,
        }


def _intervals_from_series(
    times: np.ndarray, values: np.ndarray, threshold: float, min_dur: float = 0.15
) -> list[tuple[float, float]]:
    if len(times) == 0:
        return []
    active = values >= threshold
    intervals: list[tuple[float, float]] = []
    start: float | None = None
    for t, flag in zip(times, active):
        t_f = float(t)
        if flag and start is None:
            start = t_f
        elif not flag and start is not None:
            if (t_f - start) >= min_dur:
                intervals.append((round(start, 3), round(t_f, 3)))
            start = None
    if start is not None:
        end_f = float(times[-1])
        if (end_f - start) >= min_dur:
            intervals.append((round(start, 3), round(end_f, 3)))
    return intervals


def analyze_lipsync_from_path(
    video_path: Path,
    model_manager: ModelManager | None = None,
    sample_interval_sec: float = 0.12,
    max_frames: int = 85,
) -> LipSyncAnalysisResult:
    """Analyze temporal alignment between mouth-opening motion and speech energy."""
    mgr = model_manager or get_model_manager()
    vmeta = extract_video_metadata(video_path)

    base_limitations = [
        "EXPERIMENTAL MODULE: Uses MediaPipe Mouth Aspect Ratio (MAR) dynamics vs. audio RMS speech envelope, not a trained neural SyncNet model.",
        "Audio-visual correlation can be degraded by background music, multi-speaker scenes, off-screen narration, profile poses, or low frame rate.",
    ]

    if not vmeta.has_audio_stream:
        return LipSyncAnalysisResult(
            status="no_audio",
            is_experimental=True,
            method_name="Experimental MAR-vs-RMS Temporal Alignment",
            audio_duration_sec=None,
            video_duration_sec=round(vmeta.duration_sec, 3),
            speech_intervals=[],
            mouth_movement_intervals=[],
            timeline_timestamps_sec=[],
            audio_envelope_norm=[],
            mouth_activity_norm=[],
            zero_lag_correlation=None,
            best_lag_sec=None,
            best_lag_correlation=None,
            speech_without_mouth_ratio=None,
            mouth_without_speech_ratio=None,
            sync_status_label="Unavailable (No Audio Stream)",
            confidence_note="No audio stream found in video container.",
            indicators=["Video has no audio track; lip-sync verification cannot be performed."],
            limitations=base_limitations,
        )

    try:
        loaded_audio = load_audio_safe(video_path, target_sr=TARGET_AUDIO_SR)
    except Exception as exc:
        return LipSyncAnalysisResult(
            status="no_audio",
            is_experimental=True,
            method_name="Experimental MAR-vs-RMS Temporal Alignment",
            audio_duration_sec=None,
            video_duration_sec=round(vmeta.duration_sec, 3),
            speech_intervals=[],
            mouth_movement_intervals=[],
            timeline_timestamps_sec=[],
            audio_envelope_norm=[],
            mouth_activity_norm=[],
            zero_lag_correlation=None,
            best_lag_sec=None,
            best_lag_correlation=None,
            speech_without_mouth_ratio=None,
            mouth_without_speech_ratio=None,
            sync_status_label="Unavailable (Audio Decode Failed)",
            confidence_note=f"Audio track extraction failed: {exc}",
            indicators=["Audio track could not be decoded for lip-sync analysis."],
            limitations=base_limitations,
        )

    sampled = sample_video_frames(
        video_path,
        vmeta,
        interval_sec=sample_interval_sec,
        max_frames=max_frames,
    )
    detector = FaceRegionDetector(mgr)

    frame_ts: list[float] = []
    mar_vals: list[float] = []
    faces_seen = 0

    for sf in sampled:
        boxes, landmarks_list = detector.detect_faces_and_landmarks(sf.rgb_image)
        if boxes:
            faces_seen += 1
        if landmarks_list:
            metrics = compute_landmark_metrics(
                landmarks_list[0], sf.rgb_image.shape[1], sf.rgb_image.shape[0]
            )
            if "mar" in metrics:
                frame_ts.append(sf.timestamp_sec)
                mar_vals.append(metrics["mar"])

    if faces_seen == 0:
        return LipSyncAnalysisResult(
            status="no_faces",
            is_experimental=True,
            method_name="Experimental MAR-vs-RMS Temporal Alignment",
            audio_duration_sec=round(loaded_audio.duration_sec, 3),
            video_duration_sec=round(vmeta.duration_sec, 3),
            speech_intervals=[],
            mouth_movement_intervals=[],
            timeline_timestamps_sec=[],
            audio_envelope_norm=[],
            mouth_activity_norm=[],
            zero_lag_correlation=None,
            best_lag_sec=None,
            best_lag_correlation=None,
            speech_without_mouth_ratio=None,
            mouth_without_speech_ratio=None,
            sync_status_label="Inconclusive (No Faces Detected)",
            confidence_note="No faces detected across sampled frames.",
            indicators=["No faces detected; mouth-movement tracking could not run."],
            limitations=base_limitations,
        )

    if len(frame_ts) < 6:
        return LipSyncAnalysisResult(
            status="no_landmarks",
            is_experimental=True,
            method_name="Experimental MAR-vs-RMS Temporal Alignment",
            audio_duration_sec=round(loaded_audio.duration_sec, 3),
            video_duration_sec=round(vmeta.duration_sec, 3),
            speech_intervals=[],
            mouth_movement_intervals=[],
            timeline_timestamps_sec=[],
            audio_envelope_norm=[],
            mouth_activity_norm=[],
            zero_lag_correlation=None,
            best_lag_sec=None,
            best_lag_correlation=None,
            speech_without_mouth_ratio=None,
            mouth_without_speech_ratio=None,
            sync_status_label="Inconclusive (Insufficient Mouth Landmarks)",
            confidence_note=(
                "MediaPipe mouth landmarks were unavailable or too sparse (< 6 frames) "
                "for temporal alignment."
            ),
            indicators=[
                f"Detected faces in {faces_seen} frames, but fewer than 6 frames yielded 3D mouth landmarks."
            ],
            limitations=base_limitations,
        )

    # Compute audio RMS envelope aligned to sampled mouth timestamps
    import librosa

    hop = 512
    rms = librosa.feature.rms(y=loaded_audio.samples, frame_length=1024, hop_length=hop)[0]
    rms_t = librosa.frames_to_time(np.arange(len(rms)), sr=TARGET_AUDIO_SR, hop_length=hop)
    speech_intervals = _detect_speech_intervals(rms_t, rms)

    ts_arr = np.asarray(frame_ts, dtype=np.float32)
    mar_arr = np.asarray(mar_vals, dtype=np.float32)
    # Mouth motion energy = temporal change in MAR + elevated opening above baseline
    mar_base = float(np.percentile(mar_arr, 15))
    mar_open = np.maximum(0.0, mar_arr - mar_base)
    mar_vel = np.abs(np.gradient(mar_arr))
    mouth_activity = 0.5 * mar_open + 0.5 * mar_vel

    # Interpolate audio RMS onto the exact landmark frame timestamps
    rms_interp = np.interp(ts_arr, rms_t, rms) if len(rms_t) > 1 else np.zeros_like(ts_arr)

    def _norm01(arr: np.ndarray) -> np.ndarray:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        if (hi - lo) < 1e-6:
            return np.zeros_like(arr)
        return (arr - lo) / (hi - lo)

    audio_norm = _norm01(rms_interp)
    mouth_norm = _norm01(mouth_activity)

    mouth_intervals = _intervals_from_series(ts_arr, mouth_norm, threshold=0.25)

    # Zero-lag and lagged Pearson correlation across +/- 4 frames (~ +/- 0.5s)
    zero_corr: float | None = None
    best_corr: float | None = None
    best_lag_sec: float | None = None

    if np.std(audio_norm) > 1e-4 and np.std(mouth_norm) > 1e-4:
        zero_corr = round(float(np.corrcoef(audio_norm, mouth_norm)[0, 1]), 4)
        mean_dt = float(np.median(np.diff(ts_arr))) if len(ts_arr) > 1 else sample_interval_sec
        max_shift = min(4, len(ts_arr) // 3)
        best_c = zero_corr
        best_k = 0
        for k in range(-max_shift, max_shift + 1):
            if k == 0:
                continue
            if k > 0:
                a_seg, m_seg = audio_norm[k:], mouth_norm[:-k]
            else:
                a_seg, m_seg = audio_norm[:k], mouth_norm[-k:]
            if len(a_seg) >= 4 and np.std(a_seg) > 1e-4 and np.std(m_seg) > 1e-4:
                c = float(np.corrcoef(a_seg, m_seg)[0, 1])
                if c > best_c:
                    best_c = c
                    best_k = k
        best_corr = round(best_c, 4)
        best_lag_sec = round(best_k * mean_dt, 3)

    speech_active = audio_norm >= 0.25
    mouth_active = mouth_norm >= 0.25
    speech_without_mouth = float(np.mean(speech_active & (~mouth_active)))
    mouth_without_speech = float(np.mean((~speech_active) & mouth_active))

    indicators: list[str] = []
    dur_diff = abs(loaded_audio.duration_sec - vmeta.duration_sec)
    if dur_diff > 0.75:
        indicators.append(
            f"Container duration mismatch: audio ({loaded_audio.duration_sec:.2f}s) vs video ({vmeta.duration_sec:.2f}s)."
        )

    if zero_corr is None:
        sync_label = "Inconclusive (Low Signal Variance)"
        conf_note = "Low variance in speech energy or mouth motion prevented meaningful correlation."
    elif zero_corr < 0.15 and speech_without_mouth > 0.30:
        sync_label = "Potential Synchronization Mismatch (Experimental)"
        conf_note = "Low confidence — experimental acoustic-landmark mismatch indicator."
        indicators.append(
            f"Low zero-lag correlation (r = {zero_corr:.2f}) with speech active during static mouth in {speech_without_mouth:.0%} of sampled frames."
        )
    elif best_lag_sec is not None and abs(best_lag_sec) >= 0.25 and (best_corr or 0.0) - zero_corr >= 0.20:
        sync_label = "Potential Temporal Offset Detected (Experimental)"
        conf_note = "Low-to-moderate confidence — lag alignment suggests possible A/V offset."
        indicators.append(
            f"Peak audio-mouth correlation occurs at {best_lag_sec:+.2f}s offset (r improves from {zero_corr:.2f} to {best_corr:.2f})."
        )
    elif zero_corr >= 0.35:
        sync_label = "Consistent Speech-Mouth Timing (Experimental)"
        conf_note = "Moderate experimental alignment; consistent timing does not rule out high-quality lip-sync synthesis."
        indicators.append(
            f"Positive speech-to-mouth temporal correlation (r = {zero_corr:.2f})."
        )
    else:
        sync_label = "Inconclusive Synchronization"
        conf_note = "Experimental correlation is weak or ambiguous; cannot distinguish natural pauses/noise from manipulation."
        indicators.append(
            f"Weak correlation (r = {zero_corr:.2f}) without clear offset pattern."
        )

    return LipSyncAnalysisResult(
        status="completed",
        is_experimental=True,
        method_name="Experimental MAR-vs-RMS Temporal Alignment",
        audio_duration_sec=round(loaded_audio.duration_sec, 3),
        video_duration_sec=round(vmeta.duration_sec, 3),
        speech_intervals=speech_intervals,
        mouth_movement_intervals=mouth_intervals,
        timeline_timestamps_sec=[round(float(v), 3) for v in ts_arr],
        audio_envelope_norm=[round(float(v), 4) for v in audio_norm],
        mouth_activity_norm=[round(float(v), 4) for v in mouth_norm],
        zero_lag_correlation=zero_corr,
        best_lag_sec=best_lag_sec,
        best_lag_correlation=best_corr,
        speech_without_mouth_ratio=round(speech_without_mouth, 4),
        mouth_without_speech_ratio=round(mouth_without_speech, 4),
        sync_status_label=sync_label,
        confidence_note=conf_note,
        indicators=indicators,
        limitations=base_limitations,
    )
