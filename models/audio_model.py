"""Audio deepfake model inference wrapper."""

from __future__ import annotations

import io
import json
import os
import urllib.request
import wave
from dataclasses import dataclass
from typing import Any

import numpy as np

from config import AUDIO_HOP_SEC, AUDIO_WINDOW_SEC, MAX_AUDIO_WINDOWS, TARGET_AUDIO_SR
from models.model_manager import LoadedModelBundle


@dataclass
class AudioWindowPrediction:
    """Model output for one sliding temporal window."""

    window_index: int
    start_sec: float
    end_sec: float
    fake_probability: float
    real_probability: float
    predicted_label: str
    entropy: float


@dataclass
class AudioModelInference:
    """Aggregated audio model inference output across windows."""

    model_id: str
    device: str
    available: bool
    id2label: dict[int, str]
    mean_fake_prob: float | None
    max_fake_prob: float | None
    std_fake_prob: float | None
    mean_entropy: float | None
    predicted_label: str | None
    window_predictions: list[AudioWindowPrediction]
    error_message: str | None = None


def _resolve_fake_real_indices(id2label: dict[int, str]) -> tuple[int, int]:
    """Identify which logit index corresponds to fake/spoof vs real/bonafide."""
    fake_idx = None
    real_idx = None
    for idx, name in id2label.items():
        lower = name.lower()
        if any(tok in lower for tok in ("fake", "spoof", "deepfake", "synthetic", "ai")):
            fake_idx = idx
        elif any(tok in lower for tok in ("real", "bonafide", "human", "genuine", "authentic")):
            real_idx = idx

    if fake_idx is not None and real_idx is not None:
        return fake_idx, real_idx
    if len(id2label) == 2:
        if fake_idx is not None:
            return fake_idx, 1 - fake_idx
        if real_idx is not None:
            return 1 - real_idx, real_idx
    return 0, 1


def _binary_entropy(p: float) -> float:
    """Normalized Shannon entropy in [0, 1] for binary probabilities."""
    p_clip = float(np.clip(p, 1e-7, 1.0 - 1e-7))
    q_clip = 1.0 - p_clip
    h = -(p_clip * np.log2(p_clip) + q_clip * np.log2(q_clip))
    return float(np.clip(h, 0.0, 1.0))


def _chunk_to_wav_bytes(chunk: np.ndarray, sample_rate: int) -> bytes:
    """Encode float32 mono waveform chunk into PCM16 WAV bytes for remote inference."""
    pcm = np.clip(chunk * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _infer_audio_via_hf_api(model_id: str, chunk: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Call Hugging Face Router Inference API for audio classification."""
    token = os.environ.get("HF_TOKEN", "")
    url = f"https://router.huggingface.co/hf-inference/models/{model_id}"
    wav_bytes = _chunk_to_wav_bytes(chunk, sample_rate)
    req = urllib.request.Request(
        url,
        data=wav_bytes,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "audio/wav",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    if isinstance(items, dict) and "error" in items:
        raise RuntimeError(items["error"])

    fake_p, real_p = 0.5, 0.5
    for item in items:
        lbl = str(item.get("label", "")).lower()
        sc = float(item.get("score", 0.0))
        if any(tok in lbl for tok in ("fake", "spoof", "deepfake", "synthetic", "ai")):
            fake_p = sc
        elif any(tok in lbl for tok in ("real", "bonafide", "human", "genuine", "authentic")):
            real_p = sc
    denom = fake_p + real_p
    if denom > 0:
        fake_p /= denom
        real_p /= denom
    return fake_p, real_p


def run_audio_model_inference(
    bundle: LoadedModelBundle,
    samples: np.ndarray,
    sample_rate: int = TARGET_AUDIO_SR,
) -> AudioModelInference:
    """Run sliding-window Wav2Vec2 inference over a mono waveform."""
    if len(samples) == 0:
        return AudioModelInference(
            model_id=bundle.model_id,
            device=bundle.device,
            available=False,
            id2label=bundle.id2label,
            mean_fake_prob=None,
            max_fake_prob=None,
            std_fake_prob=None,
            mean_entropy=None,
            predicted_label=None,
            window_predictions=[],
            error_message="Empty audio waveform passed to inference.",
        )

    win_samples = int(AUDIO_WINDOW_SEC * sample_rate)
    hop_samples = int(AUDIO_HOP_SEC * sample_rate)
    total_samples = len(samples)

    windows: list[tuple[int, int, np.ndarray]] = []
    if total_samples <= win_samples:
        windows.append((0, total_samples, samples))
    else:
        starts = list(range(0, max(1, total_samples - win_samples + 1), hop_samples))
        last_start = total_samples - win_samples
        if starts[-1] < last_start:
            starts.append(last_start)
        if len(starts) > MAX_AUDIO_WINDOWS:
            sel = np.linspace(0, len(starts) - 1, MAX_AUDIO_WINDOWS, dtype=int)
            starts = [starts[i] for i in sel]
        for s in starts:
            e = min(total_samples, s + win_samples)
            windows.append((s, e, samples[s:e]))

    fake_idx, real_idx = _resolve_fake_real_indices(bundle.id2label)
    predictions: list[AudioWindowPrediction] = []

    try:
        if bundle.device == "hf_inference_api":
            for idx, (s, e, chunk) in enumerate(windows):
                fake_p, real_p = _infer_audio_via_hf_api(bundle.model_id, chunk, sample_rate)
                pred_label = "Fake/Synthetic" if fake_p >= 0.5 else "Real/Human"
                predictions.append(
                    AudioWindowPrediction(
                        window_index=idx,
                        start_sec=round(s / sample_rate, 3),
                        end_sec=round(e / sample_rate, 3),
                        fake_probability=round(fake_p, 4),
                        real_probability=round(real_p, 4),
                        predicted_label=pred_label,
                        entropy=round(_binary_entropy(fake_p), 4),
                    )
                )
        else:
            import torch

            with torch.inference_mode():
                for idx, (s, e, chunk) in enumerate(windows):
                    inputs: dict[str, Any] = bundle.processor(
                        chunk,
                        sampling_rate=sample_rate,
                        return_tensors="pt",
                        padding=True,
                    )
                    inputs = {k: v.to(bundle.device) for k, v in inputs.items()}
                    outputs = bundle.model(**inputs)
                    probs = torch.softmax(outputs.logits[0], dim=-1).detach().cpu().numpy()

                    fake_p = float(probs[fake_idx]) if fake_idx < len(probs) else float(probs[0])
                    real_p = float(probs[real_idx]) if real_idx < len(probs) else float(1.0 - fake_p)
                    denom = fake_p + real_p
                    if denom > 0:
                        fake_p /= denom
                        real_p /= denom

                    pred_label = "Fake/Synthetic" if fake_p >= 0.5 else "Real/Human"
                    predictions.append(
                        AudioWindowPrediction(
                            window_index=idx,
                            start_sec=round(s / sample_rate, 3),
                            end_sec=round(e / sample_rate, 3),
                            fake_probability=round(fake_p, 4),
                            real_probability=round(real_p, 4),
                            predicted_label=pred_label,
                            entropy=round(_binary_entropy(fake_p), 4),
                        )
                    )
    except Exception as exc:
        return AudioModelInference(
            model_id=bundle.model_id,
            device=bundle.device,
            available=False,
            id2label=bundle.id2label,
            mean_fake_prob=None,
            max_fake_prob=None,
            std_fake_prob=None,
            mean_entropy=None,
            predicted_label=None,
            window_predictions=[],
            error_message=f"Audio model inference error: {exc}",
        )

    fake_scores = np.array([p.fake_probability for p in predictions], dtype=np.float32)
    entropies = np.array([p.entropy for p in predictions], dtype=np.float32)
    mean_fake = float(np.mean(fake_scores))
    max_fake = float(np.max(fake_scores))
    std_fake = float(np.std(fake_scores))
    mean_ent = float(np.mean(entropies))
    overall_label = "Fake/Synthetic" if mean_fake >= 0.5 else "Real/Human"

    return AudioModelInference(
        model_id=bundle.model_id,
        device=bundle.device,
        available=True,
        id2label=bundle.id2label,
        mean_fake_prob=round(mean_fake, 4),
        max_fake_prob=round(max_fake, 4),
        std_fake_prob=round(std_fake, 4),
        mean_entropy=round(mean_ent, 4),
        predicted_label=overall_label,
        window_predictions=predictions,
    )
