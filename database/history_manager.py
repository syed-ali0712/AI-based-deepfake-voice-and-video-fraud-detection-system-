"""Analysis history persistence and privacy-conscious retention manager."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import DB_PATH, OPT_IN_MEDIA_DIR, OUTCOME_INCONCLUSIVE, OUTCOME_MANIPULATED
from database.database import get_connection
from utils.helpers import sanitize_filename


@dataclass
class HistoryRecord:
    """Typed representation of a stored analysis history entry."""

    analysis_id: str
    file_name: str
    file_type: str
    file_size_bytes: int
    sha256: str
    timestamp_utc: str
    models_used: list[str]
    result_category: str
    summary: str
    result_payload: dict[str, Any]
    retained_media_path: str | None = None


def _row_to_record(row: Any) -> HistoryRecord:
    """Convert a sqlite3.Row into a HistoryRecord."""
    return HistoryRecord(
        analysis_id=row["analysis_id"],
        file_name=row["file_name"],
        file_type=row["file_type"],
        file_size_bytes=int(row["file_size_bytes"]),
        sha256=row["sha256"],
        timestamp_utc=row["timestamp_utc"],
        models_used=json.loads(row["models_used"]),
        result_category=row["result_category"],
        summary=row["summary"],
        result_payload=json.loads(row["result_payload_json"]),
        retained_media_path=row["retained_media_path"],
    )


class HistoryManager:
    """CRUD and aggregation interface for local SQLite analysis history."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)

    def save_analysis(
        self,
        *,
        analysis_id: str,
        file_name: str,
        file_type: str,
        file_size_bytes: int,
        sha256: str,
        timestamp_utc: str,
        models_used: list[str],
        result_category: str,
        summary: str,
        result_payload: dict[str, Any],
        retain_media_bytes: bytes | None = None,
    ) -> HistoryRecord:
        """Persist an analysis entry; raw media is saved ONLY if explicitly opted in."""
        retained_path_str: str | None = None
        if retain_media_bytes is not None:
            OPT_IN_MEDIA_DIR.mkdir(parents=True, exist_ok=True)
            safe_name = sanitize_filename(file_name)
            dest = OPT_IN_MEDIA_DIR / f"{analysis_id}_{safe_name}"
            dest.write_bytes(retain_media_bytes)
            retained_path_str = str(dest)

        payload_json = json.dumps(result_payload, default=str)
        models_json = json.dumps(models_used)

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO analyses (
                    analysis_id, file_name, file_type, file_size_bytes, sha256,
                    timestamp_utc, models_used, result_category, summary,
                    result_payload_json, retained_media_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis_id,
                    sanitize_filename(file_name),
                    file_type,
                    int(file_size_bytes),
                    sha256,
                    timestamp_utc,
                    models_json,
                    result_category,
                    summary,
                    payload_json,
                    retained_path_str,
                ),
            )

        return HistoryRecord(
            analysis_id=analysis_id,
            file_name=sanitize_filename(file_name),
            file_type=file_type,
            file_size_bytes=int(file_size_bytes),
            sha256=sha256,
            timestamp_utc=timestamp_utc,
            models_used=models_used,
            result_category=result_category,
            summary=summary,
            result_payload=result_payload,
            retained_media_path=retained_path_str,
        )

    def list_analyses(
        self,
        *,
        file_type: str | None = None,
        result_category: str | None = None,
        limit: int = 200,
    ) -> list[HistoryRecord]:
        """Query stored analyses with optional file_type and result_category filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if file_type and file_type != "All":
            clauses.append("file_type = ?")
            params.append(file_type)
        if result_category and result_category != "All":
            clauses.append("result_category = ?")
            params.append(result_category)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT * FROM analyses
            {where_sql}
            ORDER BY timestamp_utc DESC, id DESC
            LIMIT ?
        """
        params.append(int(limit))

        with get_connection(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_record(r) for r in rows]

    def get_analysis(self, analysis_id: str) -> HistoryRecord | None:
        """Retrieve a single analysis record by its unique ID."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM analyses WHERE analysis_id = ?",
                (analysis_id,),
            ).fetchone()
        return _row_to_record(row) if row is not None else None

    def delete_analysis(self, analysis_id: str) -> bool:
        """Delete an analysis entry and any opt-in retained media file."""
        record = self.get_analysis(analysis_id)
        if record is None:
            return False

        if record.retained_media_path:
            try:
                retained = Path(record.retained_media_path)
                if retained.exists():
                    retained.unlink()
            except OSError:
                pass

        with get_connection(self.db_path) as conn:
            cursor = conn.execute(
                "DELETE FROM analyses WHERE analysis_id = ?",
                (analysis_id,),
            )
            return cursor.rowcount > 0

    def get_dashboard_stats(self) -> dict[str, int]:
        """Compute genuine zero-safe aggregate counts from SQLite history."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_files,
                    SUM(CASE WHEN file_type = 'audio' THEN 1 ELSE 0 END) AS audio_files,
                    SUM(CASE WHEN file_type IN ('video', 'audiovideo') THEN 1 ELSE 0 END) AS video_files,
                    SUM(CASE WHEN result_category = ? THEN 1 ELSE 0 END) AS potential_manipulations,
                    SUM(CASE WHEN result_category = ? THEN 1 ELSE 0 END) AS inconclusive_count
                FROM analyses
                """,
                (OUTCOME_MANIPULATED, OUTCOME_INCONCLUSIVE),
            ).fetchone()

        if row is None:
            return {
                "total_files": 0,
                "audio_files": 0,
                "video_files": 0,
                "potential_manipulations": 0,
                "inconclusive_count": 0,
            }

        return {
            "total_files": int(row["total_files"] or 0),
            "audio_files": int(row["audio_files"] or 0),
            "video_files": int(row["video_files"] or 0),
            "potential_manipulations": int(row["potential_manipulations"] or 0),
            "inconclusive_count": int(row["inconclusive_count"] or 0),
        }
