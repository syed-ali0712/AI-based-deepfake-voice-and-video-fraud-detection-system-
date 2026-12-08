"""General helper utilities for formatting, IDs, and safe error reporting."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from pathlib import Path


def generate_analysis_id() -> str:
    """Generate a unique, traceable analysis identifier (e.g., TG-20261204-A1B2C3D4)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    short_uid = uuid.uuid4().hex[:8].upper()
    return f"TG-{stamp}-{short_uid}"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_bytes(num_bytes: int | float) -> str:
    """Format byte count into human-readable units."""
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:.2f} GB"


def format_duration(seconds: float | None) -> str:
    """Format seconds into MM:SS.s or SS.ss."""
    if seconds is None or seconds < 0:
        return "N/A"
    if seconds < 60:
        return f"{seconds:.2f}s"
    mins, secs = divmod(seconds, 60)
    return f"{int(mins)}m {secs:04.1f}s"


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._\- ()]", "_", base).strip()
    return cleaned or "uploaded_media"


def sanitize_error_message(err: Exception | str) -> str:
    """Remove local filesystem paths from error messages shown in the UI or reports."""
    text = str(err)
    # Redact Windows drive paths and POSIX home/tmp paths
    text = re.sub(r"[A-Za-z]:\\[^\s\"']+", "[REDACTED_PATH]", text)
    text = re.sub(r"/(?:Users|home|tmp|var|etc)/[^\s\"']+", "[REDACTED_PATH]", text)
    return text
