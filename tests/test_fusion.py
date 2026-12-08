"""Tests for uncertainty- and conflict-aware multimodal fusion engine."""

from __future__ import annotations

from config import (
    OUTCOME_AUTHENTIC_INDICATORS,
    OUTCOME_INCONCLUSIVE,
    OUTCOME_MANIPULATED,
)
from models.audio_model import AudioModelInference
from modules.audio_detector import AudioAnalysisResult
from modules.fusion_engine import fuse_multimodal_evidence
from modules.lipsync_detector import LipSyncAnalysisResult
from modules.video_detector import VideoAnalysisResult
from utils.preprocessing import VideoMetadata


def _mock_audio_res(
    *,
    available: bool = True,
    mean_fake: float = 0.85,
    entropy: float = 0.25,
    std: float = 0.05,
    duration: float = 4.0,
) -> AudioAnalysisResult:
    inf = AudioModelInference(
        model_id="mock-audio",
        device="cpu",
        available=available,
        id2label={0: "fake", 1: "real"},
        mean_fake_prob=mean_fake if available else None,
        max_fake_prob=mean_fake if available else None,
        std_fake_prob=std if available else None,
        mean_entropy=entropy if available else None,
        predicted_label="Fake/Synthetic" if mean_fake >= 0.5 else "Real/Human",
        window_predictions=[],
    )
    return AudioAnalysisResult(
        analysis_id="TG-MOCK-A",
        timestamp_utc="2026-12-04T00:00:00Z",
        file_name="mock.wav",
        file_size_bytes=1024,
        sha256="a" * 64,
        status="completed" if available else "fallback_only",
        model_id="mock-audio",
        model_name="Mock Audio",
        model_license="Apache-2.0",
        device_used="cpu",
        sample_rate_original=16000,
        sample_rate_processed=16000,
        channels_original=1,
        duration_sec=duration,
        backend_used="soundfile",
        features=None,
        model_inference=inf,
    )


def _mock_video_res(
    *,
    status: str = "completed",
    mean_fake: float | None = 0.82,
    entropy: float | None = 0.25,
    frames_with_faces: int = 10,
) -> VideoAnalysisResult:
    return VideoAnalysisResult(
        analysis_id="TG-MOCK-V",
        timestamp_utc="2026-12-04T00:00:00Z",
        file_name="mock.mp4",
        file_size_bytes=2048,
        sha256="b" * 64,
        status=status,
        model_id="mock-video",
        model_name="Mock Video",
        model_license="Apache-2.0",
        device_used="cpu",
        face_detector_backend="mock",
        metadata=VideoMetadata(5.0, 25.0, 125, 640, 480, True, "mp4v"),
        frames_analysed=10,
        frames_with_faces=frames_with_faces,
        total_face_detections=frames_with_faces,
        max_faces_in_frame=1,
        mean_fake_prob=mean_fake,
        max_fake_prob=mean_fake,
        std_fake_prob=0.05 if mean_fake is not None else None,
        mean_entropy=entropy,
        suspicious_timestamps=[1.0] if (mean_fake or 0) >= 0.6 else [],
        frame_results=[],
    )


def test_fusion_strong_manipulation_both_modalities() -> None:
    dec = fuse_multimodal_evidence(
        audio_result=_mock_audio_res(mean_fake=0.88, entropy=0.2),
        video_result=_mock_video_res(mean_fake=0.84, entropy=0.2),
    )
    assert dec.outcome == OUTCOME_MANIPULATED
    assert dec.conflict_detected is False


def test_fusion_consistent_authentic_indicators() -> None:
    dec = fuse_multimodal_evidence(
        audio_result=_mock_audio_res(mean_fake=0.12, entropy=0.22),
        video_result=_mock_video_res(mean_fake=0.15, entropy=0.24),
    )
    assert dec.outcome == OUTCOME_AUTHENTIC_INDICATORS


def test_fusion_unavailable_models_returns_inconclusive() -> None:
    dec = fuse_multimodal_evidence(
        audio_result=_mock_audio_res(available=False),
        video_result=_mock_video_res(status="no_faces", mean_fake=None, frames_with_faces=0),
    )
    assert dec.outcome == OUTCOME_INCONCLUSIVE
    assert dec.evidence_index is None


def test_fusion_moderate_conflict_returns_inconclusive() -> None:
    dec = fuse_multimodal_evidence(
        audio_result=_mock_audio_res(mean_fake=0.66, entropy=0.65),
        video_result=_mock_video_res(mean_fake=0.22, entropy=0.30),
    )
    assert dec.conflict_detected is True
    assert dec.outcome == OUTCOME_INCONCLUSIVE
    assert dec.conflict_summary is not None


def test_fusion_experimental_lipsync_never_solely_declares_deepfake() -> None:
    sync = LipSyncAnalysisResult(
        status="completed",
        is_experimental=True,
        method_name="Experimental",
        audio_duration_sec=4.0,
        video_duration_sec=4.0,
        speech_intervals=[(0.5, 3.0)],
        mouth_movement_intervals=[],
        timeline_timestamps_sec=[0.5, 1.0],
        audio_envelope_norm=[0.8, 0.9],
        mouth_activity_norm=[0.0, 0.0],
        zero_lag_correlation=0.05,
        best_lag_sec=0.0,
        best_lag_correlation=0.05,
        speech_without_mouth_ratio=0.80,
        mouth_without_speech_ratio=0.0,
        sync_status_label="Mismatch",
        confidence_note="Experimental",
    )
    dec = fuse_multimodal_evidence(
        video_result=_mock_video_res(status="no_faces", mean_fake=None, frames_with_faces=0),
        lipsync_result=sync,
    )
    assert dec.outcome == OUTCOME_INCONCLUSIVE
