"""Cryptographic hashing utilities for media traceability."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import BinaryIO


def compute_sha256_bytes(data: bytes) -> str:
    """Compute SHA-256 hex digest for an in-memory byte buffer."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_stream(stream: BinaryIO, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest from a seekable binary stream without loading all into RAM."""
    pos = stream.tell() if stream.seekable() else None
    if stream.seekable():
        stream.seek(0)
    digest = hashlib.sha256()
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        digest.update(chunk)
    if pos is not None:
        stream.seek(pos)
    return digest.hexdigest()


def compute_sha256_file(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest for a file on disk."""
    path = Path(file_path)
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()
