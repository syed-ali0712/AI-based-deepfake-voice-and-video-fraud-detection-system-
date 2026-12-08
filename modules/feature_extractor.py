"""Acoustic and visual forensic feature extraction for TRUTHGUARD AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import librosa
import numpy as np

from config import TARGET_AUDIO_SR

# Standard MediaPipe 468-point FaceMesh indices for mouth & eyes
_UPPER_LIP_IDX = 13
_LOWER_LIP_IDX = 14
_LEFT_MOUTH_IDX = 78
_RIGHT_MOUTH_IDX = 308

_LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
_RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)


@dataclass
class AudioFeatures:
    """Measurable acoustic descriptors extracted from a 16 kHz mono waveform."""

    sample_rate: int
    duration_sec: float
    waveform_preview_t: list[float]
    waveform_preview_amp: list[float]
    frame_times_sec: list[float]
    mfcc_mean: list[float]
    mfcc_std: list[float]
    mel_spec_db: list[list[float]]
    mel_times_sec: list[float]
    mel_freqs_hz: list[float]
    spectral_centroid_mean: float
    spectral_centroid_std: float
    spectral_centroid_series: list[float]
    spectral_flatness_mean: float
    spectral_flatness_std: float
    spectral_flatness_series: list[float]
    zcr_mean: float
    zcr_std: float
    zcr_series: list[float]
    rms_mean: float
    rms_std: float
    rms_series: list[float]
    f0_mean_hz: float | None
    f0_std_hz: float | None
    voiced_ratio: float
    speech_intervals: list[tuple[float, float]]
    temporal_flux_spikes: int
    indicators: list[str] = field(default_factory=list)


def _detect_speech_intervals(
    times: np.ndarray,
    rms: np.ndarray,
    min_speech_sec: float = 0.15,
) -> list[tuple[float, float]]:
    """Derive active speech intervals from RMS envelope above adaptive noise floor."""
    if len(rms) == 0:
        return []
    noise_floor = float(np.percentile(rms, 20))
    peak = float(np.max(rms))
    if peak < 1e-5:
        return []
    threshold = max(noise_floor * 2.2, peak * 0.12, 1e-4)
    active = rms >= threshold

    intervals: list[tuple[float, float]] = []
    start_t: float | None = None
    for idx, flag in enumerate(active):
        t = float(times[idx])
        if flag and start_t is None:
            start_t = t
        elif not flag and start_t is not None:
            if (t - start_t) >= min_speech_sec:
                intervals.append((round(start_t, 3), round(t, 3)))
            start_t = None
    if start_t is not None:
        end_t = float(times[-1])
        if (end_t - start_t) >= min_speech_sec:
            intervals.append((round(start_t, 3), round(end_t, 3)))
    return intervals


def extract_audio_features(
    samples: np.ndarray,
    sample_rate: int = TARGET_AUDIO_SR,
) -> AudioFeatures:
    """Compute acoustic features without treating any single anomaly as proof of fake."""
    y = np.asarray(samples, dtype=np.float32)
    duration_sec = float(len(y) / sample_rate)

    # Downsampled waveform for responsive Plotly charts (max ~1500 points)
    max_pts = 1500
    if len(y) > max_pts:
        step = max(1, len(y) // max_pts)
        y_prev = y[::step]
        t_prev = np.arange(0, len(y), step, dtype=np.float32) / sample_rate
    else:
        y_prev = y
        t_prev = np.arange(len(y), dtype=np.float32) / sample_rate

    hop_length = 512
    n_fft = min(2048, max(512, len(y)))

    rms = librosa.feature.rms(y=y, frame_length=min(1024, len(y)), hop_length=hop_length)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length)[0]
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=n_fft, hop_length=hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=min(1024, len(y)), hop_length=hop_length)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=13, n_fft=n_fft, hop_length=hop_length)

    frame_times = librosa.frames_to_time(np.arange(len(rms)), sr=sample_rate, hop_length=hop_length)

    # Mel spectrogram (64 bands, decimated in time if long for lightweight JSON/Plotly)
    mel = librosa.feature.melspectrogram(y=y, sr=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_times = librosa.frames_to_time(np.arange(mel_db.shape[1]), sr=sample_rate, hop_length=hop_length)
    mel_freqs = librosa.mel_frequencies(n_mels=64, fmin=0.0, fmax=sample_rate / 2.0)

    if mel_db.shape[1] > 240:
        idx = np.linspace(0, mel_db.shape[1] - 1, 240, dtype=int)
        mel_db_ds = mel_db[:, idx]
        mel_times_ds = mel_times[idx]
    else:
        mel_db_ds = mel_db
        mel_times_ds = mel_times

    # Fundamental frequency estimation via YIN
    f0_mean: float | None = None
    f0_std: float | None = None
    voiced_ratio = 0.0
    try:
        f0 = librosa.yin(
            y,
            fmin=65.0,
            fmax=450.0,
            sr=sample_rate,
            frame_length=min(2048, max(512, len(y))),
            hop_length=hop_length,
        )
        # Filter plausible human pitch frames with non-silent RMS
        min_len = min(len(f0), len(rms))
        rms_thresh = max(float(np.max(rms)) * 0.1, 1e-4)
        valid_mask = (
            np.isfinite(f0[:min_len])
            & (f0[:min_len] > 70.0)
            & (f0[:min_len] < 440.0)
            & (rms[:min_len] >= rms_thresh)
        )
        voiced_ratio = float(np.mean(valid_mask)) if min_len > 0 else 0.0
        if np.any(valid_mask):
            valid_f0 = f0[:min_len][valid_mask]
            f0_mean = round(float(np.mean(valid_f0)), 2)
            f0_std = round(float(np.std(valid_f0)), 2)
    except Exception:
        pass

    speech_intervals = _detect_speech_intervals(frame_times, rms)

    # Temporal flux spikes (abrupt frame-to-frame RMS / spectral discontinuities)
    flux_spikes = 0
    if len(rms) > 4:
        rms_diff = np.abs(np.diff(rms))
        med = float(np.median(rms_diff))
        mad = float(np.median(np.abs(rms_diff - med))) + 1e-6
        flux_spikes = int(np.sum(rms_diff > (med + 6.0 * mad)))

    indicators: list[str] = []
    flat_mean = float(np.mean(flatness))
    if flat_mean > 0.25:
        indicators.append(
            f"Elevated mean spectral flatness ({flat_mean:.3f}), which can occur with noise, heavy compression, or vocoder artifacts."
        )
    if f0_std is not None and f0_std < 8.0 and voiced_ratio > 0.2:
        indicators.append(
            f"Low pitch variation (F0 std = {f0_std:.1f} Hz), indicating monotonic or steady intonation."
        )
    if flux_spikes >= 3:
        indicators.append(
            f"Detected {flux_spikes} abrupt temporal energy discontinuities across analysis frames."
        )
    if not speech_intervals:
        indicators.append(
            "Low or absent active speech energy; clip may be silent, non-speech, or very quiet."
        )

    return AudioFeatures(
        sample_rate=sample_rate,
        duration_sec=round(duration_sec, 3),
        waveform_preview_t=[round(float(v), 4) for v in t_prev],
        waveform_preview_amp=[round(float(v), 5) for v in y_prev],
        frame_times_sec=[round(float(v), 3) for v in frame_times],
        mfcc_mean=[round(float(v), 4) for v in np.mean(mfcc, axis=1)],
        mfcc_std=[round(float(v), 4) for v in np.std(mfcc, axis=1)],
        mel_spec_db=[[round(float(x), 2) for x in row] for row in mel_db_ds],
        mel_times_sec=[round(float(v), 3) for v in mel_times_ds],
        mel_freqs_hz=[round(float(v), 1) for v in mel_freqs],
        spectral_centroid_mean=round(float(np.mean(centroid)), 2),
        spectral_centroid_std=round(float(np.std(centroid)), 2),
        spectral_centroid_series=[round(float(v), 2) for v in centroid],
        spectral_flatness_mean=round(flat_mean, 5),
        spectral_flatness_std=round(float(np.std(flatness)), 5),
        spectral_flatness_series=[round(float(v), 5) for v in flatness],
        zcr_mean=round(float(np.mean(zcr)), 5),
        zcr_std=round(float(np.std(zcr)), 5),
        zcr_series=[round(float(v), 5) for v in zcr],
        rms_mean=round(float(np.mean(rms)), 5),
        rms_std=round(float(np.std(rms)), 5),
        rms_series=[round(float(v), 5) for v in rms],
        f0_mean_hz=f0_mean,
        f0_std_hz=f0_std,
        voiced_ratio=round(voiced_ratio, 4),
        speech_intervals=speech_intervals,
        temporal_flux_spikes=flux_spikes,
        indicators=indicators,
    )


def compute_landmark_metrics(
    landmarks: Any,
    img_w: int,
    img_h: int,
) -> dict[str, float]:
    """Compute Mouth Aspect Ratio (MAR) and Eye Aspect Ratio (EAR) from MediaPipe landmarks."""
    if not landmarks or len(landmarks) < 400:
        return {}

    def _pt(idx: int) -> np.ndarray:
        lm = landmarks[idx]
        return np.array([lm.x * img_w, lm.y * img_h], dtype=np.float32)

    # Mouth Aspect Ratio
    mouth_v = float(np.linalg.norm(_pt(_UPPER_LIP_IDX) - _pt(_LOWER_LIP_IDX)))
    mouth_h = float(np.linalg.norm(_pt(_LEFT_MOUTH_IDX) - _pt(_RIGHT_MOUTH_IDX)))
    mar = mouth_v / max(mouth_h, 1e-3)

    # Eye Aspect Ratio (average of left and right)
    def _ear(indices: tuple[int, int, int, int, int, int]) -> float:
        p1, p2, p3, p4, p5, p6 = [_pt(i) for i in indices]
        v1 = float(np.linalg.norm(p2 - p6))
        v2 = float(np.linalg.norm(p3 - p5))
        horiz = float(np.linalg.norm(p1 - p4))
        return (v1 + v2) / max(2.0 * horiz, 1e-3)

    ear = 0.5 * (_ear(_LEFT_EYE_IDX) + _ear(_RIGHT_EYE_IDX))
    return {"mar": round(mar, 4), "ear": round(ear, 4)}


def compute_face_visual_metrics(
    rgb_image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> dict[str, float]:
    """Measure non-classifier visual indicators: boundary sharpness ratio & lighting delta."""
    h, w = rgb_image.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w, x2), min(h, y2)
    face_roi = rgb_image[y1c:y2c, x1c:x2c]
    if face_roi.size == 0 or face_roi.shape[0] < 16 or face_roi.shape[1] < 16:
        return {}

    gray_face = cv2.cvtColor(face_roi, cv2.COLOR_RGB2GRAY)
    fh, fw = gray_face.shape
    inner = gray_face[fh // 6 : (5 * fh) // 6, fw // 6 : (5 * fw) // 6]
    inner_sharpness = float(cv2.Laplacian(inner, cv2.CV_64F).var()) if inner.size > 0 else 0.0
    full_sharpness = float(cv2.Laplacian(gray_face, cv2.CV_64F).var())

    # Expanded surrounding context ring for luminance comparison
    pad_x = max(10, (x2c - x1c) // 4)
    pad_y = max(10, (y2c - y1c) // 4)
    ox1, oy1 = max(0, x1c - pad_x), max(0, y1c - pad_y)
    ox2, oy2 = min(w, x2c + pad_x), min(h, y2c + pad_y)
    outer_roi = rgb_image[oy1:oy2, ox1:ox2]
    face_luma = float(np.mean(gray_face))
    outer_luma = float(np.mean(cv2.cvtColor(outer_roi, cv2.COLOR_RGB2GRAY)))

    return {
        "inner_sharpness": round(inner_sharpness, 2),
        "full_sharpness": round(full_sharpness, 2),
        "boundary_sharpness_ratio": round(
            inner_sharpness / max(full_sharpness, 1e-3), 3
        ),
        "face_bg_luma_delta": round(abs(face_luma - outer_luma), 2),
    }
