"""Tests for video validation, missing faces, multi-face handling, and missing audio."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from models.video_model import FaceBox
from modules.lipsync_detector import analyze_lipsync_from_path
from modules.video_detector import analyze_video_bytes
from tests.conftest import make_mp4_bytes
from utils.preprocessing import secure_temp_media_file


class _FailingVideoManager:
    def get_hardware_profile(self, force_cpu: bool = False):
        return None

    def load_video_model(self, model_id: str, force_cpu: bool = False):
        return None, "Simulated model load failure"

    def ensure_face_landmarker_asset(self):
        return None, "Offline"


def test_video_missing_faces_returns_no_faces(tmp_path: Path) -> None:
    mp4_bytes = make_mp4_bytes(tmp_path, duration_sec=1.2, with_audio=False)
    res = analyze_video_bytes(
        filename="no_faces.mp4",
        data=mp4_bytes,
        sample_interval_sec=0.4,
        max_frames=6,
        run_ai_model=False,
        model_manager=_FailingVideoManager(),  # type: ignore[arg-type]
    )
    assert res.status == "no_faces"
    assert res.frames_analysed >= 2
    assert res.frames_with_faces == 0
    assert res.mean_fake_prob is None


def test_corrupted_mp4_fails_cleanly() -> None:
    corrupted = b"\x00\x00\x00\x18ftypmp42" + b"\xab" * 200
    res = analyze_video_bytes(
        filename="corrupt.mp4",
        data=corrupted,
        run_ai_model=False,
        model_manager=_FailingVideoManager(),  # type: ignore[arg-type]
    )
    assert res.status == "failed"
    assert res.error_message is not None


def test_multi_face_tracking_counts(tmp_path: Path) -> None:
    mp4_bytes = make_mp4_bytes(tmp_path, duration_sec=1.0, with_audio=False)
    two_boxes = [
        FaceBox(x1=10, y1=10, x2=80, y2=80, confidence=0.9, detector_backend="mock"),
        FaceBox(x1=110, y1=10, x2=180, y2=80, confidence=0.88, detector_backend="mock"),
    ]
    with patch(
        "models.video_model.FaceRegionDetector.detect_faces_and_landmarks",
        return_value=(two_boxes, []),
    ):
        res = analyze_video_bytes(
            filename="multiface.mp4",
            data=mp4_bytes,
            sample_interval_sec=0.5,
            max_frames=4,
            run_ai_model=False,
            model_manager=_FailingVideoManager(),  # type: ignore[arg-type]
        )
    assert res.max_faces_in_frame == 2
    assert res.frames_with_faces == res.frames_analysed
    assert any("multiple faces" in ind.lower() for ind in res.detected_indicators)


def test_lipsync_missing_audio_stream(tmp_path: Path) -> None:
    mp4_bytes = make_mp4_bytes(tmp_path, duration_sec=1.2, with_audio=False)
    with secure_temp_media_file(mp4_bytes, ".mp4") as p:
        ls = analyze_lipsync_from_path(p, model_manager=_FailingVideoManager())  # type: ignore[arg-type]
    assert ls.status == "no_audio"
    assert ls.is_experimental is True


def test_lipsync_muxed_audio_no_faces(tmp_path: Path) -> None:
    mp4_bytes = make_mp4_bytes(tmp_path, duration_sec=1.2, with_audio=True)
    with secure_temp_media_file(mp4_bytes, ".mp4") as p:
        ls = analyze_lipsync_from_path(p, model_manager=_FailingVideoManager())  # type: ignore[arg-type]
    assert ls.status == "no_faces"
    assert ls.audio_duration_sec is not None
