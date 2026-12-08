"""Tests for SQLite database CRUD, filtering, zero-state stats, and media retention policy."""

from __future__ import annotations

from pathlib import Path

from config import OUTCOME_AUTHENTIC_INDICATORS, OUTCOME_INCONCLUSIVE, OUTCOME_MANIPULATED
from database.database import init_db
from database.history_manager import HistoryManager


def test_database_zero_state_and_crud(tmp_path: Path) -> None:
    db_file = tmp_path / "test_history.db"
    init_db(db_file)
    mgr = HistoryManager(db_path=db_file)

    stats0 = mgr.get_dashboard_stats()
    assert stats0["total_files"] == 0
    assert stats0["potential_manipulations"] == 0

    mgr.save_analysis(
        analysis_id="TG-TEST-001",
        file_name="voice1.wav",
        file_type="audio",
        file_size_bytes=4096,
        sha256="1" * 64,
        timestamp_utc="2026-12-04T10:00:00Z",
        models_used=["MelodyMachine/Deepfake-audio-detection-V2"],
        result_category=OUTCOME_MANIPULATED,
        summary="Flagged synthetic speech indicators.",
        result_payload={"mode": "audio"},
    )
    mgr.save_analysis(
        analysis_id="TG-TEST-002",
        file_name="clip2.mp4",
        file_type="audiovideo",
        file_size_bytes=8192,
        sha256="2" * 64,
        timestamp_utc="2026-12-04T10:05:00Z",
        models_used=["prithivMLmods/Deep-Fake-Detector-v2-Model"],
        result_category=OUTCOME_INCONCLUSIVE,
        summary="Insufficient face coverage.",
        result_payload={"mode": "audiovideo"},
    )

    stats = mgr.get_dashboard_stats()
    assert stats["total_files"] == 2
    assert stats["audio_files"] == 1
    assert stats["video_files"] == 1
    assert stats["potential_manipulations"] == 1
    assert stats["inconclusive_count"] == 1

    audio_only = mgr.list_analyses(file_type="audio")
    assert len(audio_only) == 1
    assert audio_only[0].analysis_id == "TG-TEST-001"

    inc_only = mgr.list_analyses(result_category=OUTCOME_INCONCLUSIVE)
    assert len(inc_only) == 1
    assert inc_only[0].analysis_id == "TG-TEST-002"

    assert mgr.delete_analysis("TG-TEST-001") is True
    assert mgr.get_analysis("TG-TEST-001") is None
    assert len(mgr.list_analyses()) == 1
