"""Tests for security-first file validation and SHA-256 hashing."""

from __future__ import annotations

from config import MAX_AUDIO_SIZE_BYTES
from modules.file_validator import validate_uploaded_bytes
from utils.hashing import compute_sha256_bytes


def test_valid_wav_upload(valid_wav_bytes: bytes) -> None:
    res = validate_uploaded_bytes("sample_voice.wav", valid_wav_bytes, expected_kind="audio")
    assert res.is_valid is True
    assert res.media_type == "audio"
    assert res.sha256 == compute_sha256_bytes(valid_wav_bytes)


def test_empty_file_rejected() -> None:
    res = validate_uploaded_bytes("empty.wav", b"", expected_kind="audio")
    assert res.is_valid is False
    assert "empty" in (res.error_message or "").lower()


def test_unsupported_extension_rejected() -> None:
    res = validate_uploaded_bytes("payload.exe", b"MZ" + b"\x00" * 100)
    assert res.is_valid is False
    assert "unsupported" in (res.error_message or "").lower()


def test_spoofed_magic_bytes_rejected() -> None:
    res = validate_uploaded_bytes("fake.wav", b"NOT_A_RIFF_HEADER" + b"\x00" * 100, expected_kind="audio")
    assert res.is_valid is False
    assert "riff/wave" in (res.error_message or "").lower()


def test_spoofed_mp4_magic_bytes_rejected() -> None:
    res = validate_uploaded_bytes("fake.mp4", b"<html>not a video</html>" * 5, expected_kind="video")
    assert res.is_valid is False
    assert "signature" in (res.error_message or "").lower()


def test_kind_mismatch_rejected(valid_wav_bytes: bytes) -> None:
    res = validate_uploaded_bytes("voice.wav", valid_wav_bytes, expected_kind="video")
    assert res.is_valid is False
    assert "expected a video" in (res.error_message or "").lower()


def test_oversized_audio_rejected() -> None:
    # Construct minimal valid RIFF/WAVE header exceeding limit
    header = b"RIFF\x00\x00\x00\x00WAVEfmt "
    oversized = header + b"\x00" * (MAX_AUDIO_SIZE_BYTES + 1)
    res = validate_uploaded_bytes("huge.wav", oversized, expected_kind="audio")
    assert res.is_valid is False
    assert "exceeds" in (res.error_message or "").lower()


def test_path_traversal_filename_sanitized(valid_wav_bytes: bytes) -> None:
    res = validate_uploaded_bytes("../../etc/passwd/clip.wav", valid_wav_bytes, expected_kind="audio")
    assert res.is_valid is True
    assert res.sanitized_name == "clip.wav"
