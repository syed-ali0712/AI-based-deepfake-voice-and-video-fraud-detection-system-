"""Tests for audio preprocessing, feature extraction, fallback, and AI failure handling."""

from __future__ import annotations

from modules.audio_detector import analyze_audio_bytes


class _FailingModelManager:
    """Mock ModelManager simulating offline/corrupted model load failure."""

    def load_audio_model(self, model_id: str, force_cpu: bool = False):
        return None, "Simulated offline model download error"


def test_audio_feature_pipeline_no_ai(valid_wav_bytes: bytes) -> None:
    res = analyze_audio_bytes(
        filename="synth_tone.wav",
        data=valid_wav_bytes,
        run_ai_model=False,
    )
    assert res.status == "fallback_only"
    assert res.features is not None
    assert res.features.sample_rate == 16000
    assert len(res.features.mfcc_mean) == 13
    assert len(res.features.speech_intervals) >= 1
    assert res.error_message is None


def test_audio_model_load_failure_falls_back_cleanly(valid_wav_bytes: bytes) -> None:
    res = analyze_audio_bytes(
        filename="synth_tone.wav",
        data=valid_wav_bytes,
        run_ai_model=True,
        model_manager=_FailingModelManager(),  # type: ignore[arg-type]
    )
    assert res.status == "fallback_only"
    assert res.features is not None
    assert any("could not be loaded" in lim.lower() for lim in res.limitations)


def test_corrupted_wav_rejected_gracefully() -> None:
    corrupted = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\xff" * 120
    res = analyze_audio_bytes(
        filename="corrupt.wav",
        data=corrupted,
        run_ai_model=False,
    )
    assert res.status == "failed"
    assert res.error_message is not None


def test_very_short_audio_rejected(short_wav_bytes: bytes) -> None:
    res = analyze_audio_bytes(
        filename="short.wav",
        data=short_wav_bytes,
        run_ai_model=False,
    )
    assert res.status == "failed"
    assert "short" in (res.error_message or "").lower()
