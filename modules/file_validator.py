"""Security-first media file validation for TRUTHGUARD AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from config import (
    ALLOWED_AUDIO_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    MAX_AUDIO_SIZE_BYTES,
    MAX_VIDEO_SIZE_BYTES,
    MIN_FILE_SIZE_BYTES,
)
from utils.hashing import compute_sha256_bytes
from utils.helpers import format_bytes, sanitize_filename

MediaKind = Literal["audio", "video"]


@dataclass(frozen=True)
class ValidationResult:
    """Structured result of uploaded file validation."""

    is_valid: bool
    media_type: MediaKind | None
    sanitized_name: str
    extension: str
    size_bytes: int
    sha256: str | None = None
    error_message: str | None = None
    warnings: list[str] = field(default_factory=list)


def _matches_audio_magic(header: bytes, ext: str) -> tuple[bool, str | None]:
    """Check magic-byte signatures for supported audio containers."""
    if len(header) < 12:
        return False, "File header is too short to be a valid audio file."

    if ext == ".wav":
        if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
            return True, None
        return False, "File extension is .wav, but RIFF/WAVE header signature is missing."

    if ext == ".flac":
        if header[:4] == b"fLaC":
            return True, None
        return False, "File extension is .flac, but fLaC signature is missing."

    if ext == ".ogg":
        if header[:4] == b"OggS":
            return True, None
        return False, "File extension is .ogg, but OggS signature is missing."

    if ext == ".mp3":
        if header[:3] == b"ID3":
            return True, None
        if header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
            return True, None
        return False, "File extension is .mp3, but neither ID3 tag nor MPEG frame sync was found."

    if ext == ".m4a":
        if header[4:8] == b"ftyp":
            return True, None
        return False, "File extension is .m4a, but ISO BMFF 'ftyp' box is missing."

    return False, f"Unsupported audio extension: {ext}"


def _matches_video_magic(header: bytes, ext: str) -> tuple[bool, str | None]:
    """Check magic-byte signatures for supported video containers."""
    if len(header) < 12:
        return False, "File header is too short to be a valid video file."

    if ext in {".mp4", ".mov"}:
        if header[4:8] == b"ftyp" or header[4:8] in {b"moov", b"mdat", b"wide", b"free"}:
            return True, None
        return False, f"File extension is {ext}, but ISO/QuickTime atom signature is missing."

    if ext == ".avi":
        if header[:4] == b"RIFF" and header[8:12] == b"AVI ":
            return True, None
        return False, "File extension is .avi, but RIFF/AVI signature is missing."

    if ext == ".mkv":
        if header[:4] == b"\x1a\x45\xdf\xa3":
            return True, None
        return False, "File extension is .mkv, but Matroska/EBML header signature is missing."

    return False, f"Unsupported video extension: {ext}"


def validate_uploaded_bytes(
    filename: str,
    data: bytes,
    expected_kind: MediaKind | None = None,
) -> ValidationResult:
    """Validate an uploaded file buffer for type, size, magic bytes, and traceability hash."""
    clean_name = sanitize_filename(filename or "")
    ext = Path(clean_name).suffix.lower()
    size_bytes = len(data)

    if not filename or not clean_name:
        return ValidationResult(
            is_valid=False,
            media_type=None,
            sanitized_name="invalid",
            extension=ext,
            size_bytes=size_bytes,
            error_message="Missing or invalid filename.",
        )

    if size_bytes == 0:
        return ValidationResult(
            is_valid=False,
            media_type=None,
            sanitized_name=clean_name,
            extension=ext,
            size_bytes=0,
            error_message="Uploaded file is empty (0 bytes).",
        )

    if size_bytes < MIN_FILE_SIZE_BYTES:
        return ValidationResult(
            is_valid=False,
            media_type=None,
            sanitized_name=clean_name,
            extension=ext,
            size_bytes=size_bytes,
            error_message=(
                f"File is too small ({size_bytes} bytes) to contain valid media."
            ),
        )

    if ext in ALLOWED_AUDIO_EXTENSIONS:
        detected_kind: MediaKind = "audio"
        max_bytes = MAX_AUDIO_SIZE_BYTES
    elif ext in ALLOWED_VIDEO_EXTENSIONS:
        detected_kind = "video"
        max_bytes = MAX_VIDEO_SIZE_BYTES
    else:
        allowed = sorted(ALLOWED_AUDIO_EXTENSIONS | ALLOWED_VIDEO_EXTENSIONS)
        return ValidationResult(
            is_valid=False,
            media_type=None,
            sanitized_name=clean_name,
            extension=ext,
            size_bytes=size_bytes,
            error_message=(
                f"Unsupported file format '{ext or 'none'}'. "
                f"Allowed formats: {', '.join(allowed)}"
            ),
        )

    if expected_kind is not None and detected_kind != expected_kind:
        return ValidationResult(
            is_valid=False,
            media_type=detected_kind,
            sanitized_name=clean_name,
            extension=ext,
            size_bytes=size_bytes,
            error_message=(
                f"Expected a {expected_kind} file, but received a {detected_kind} file ({ext})."
            ),
        )

    if size_bytes > max_bytes:
        return ValidationResult(
            is_valid=False,
            media_type=detected_kind,
            sanitized_name=clean_name,
            extension=ext,
            size_bytes=size_bytes,
            error_message=(
                f"File size ({format_bytes(size_bytes)}) exceeds the security limit of "
                f"{format_bytes(max_bytes)} for {detected_kind} uploads."
            ),
        )

    header = data[:64]
    if detected_kind == "audio":
        sig_ok, sig_err = _matches_audio_magic(header, ext)
    else:
        sig_ok, sig_err = _matches_video_magic(header, ext)

    if not sig_ok:
        return ValidationResult(
            is_valid=False,
            media_type=detected_kind,
            sanitized_name=clean_name,
            extension=ext,
            size_bytes=size_bytes,
            error_message=sig_err or "File header signature verification failed.",
        )

    warnings: list[str] = []
    if ext == ".m4a":
        warnings.append(
            "M4A decoding relies on the local PyAV/FFmpeg backend; verify stream metadata."
        )
    if ext == ".mkv":
        warnings.append(
            "MKV container support depends on installed codecs inside the local decoder."
        )

    sha256 = compute_sha256_bytes(data)
    return ValidationResult(
        is_valid=True,
        media_type=detected_kind,
        sanitized_name=clean_name,
        extension=ext,
        size_bytes=size_bytes,
        sha256=sha256,
        warnings=warnings,
    )
