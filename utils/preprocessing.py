"""Safe temporary file handling and audio/video preprocessing utilities."""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import librosa
import numpy as np
import soundfile as sf

from config import (
    DEFAULT_MAX_FRAMES,
    DEFAULT_SAMPLE_INTERVAL_SEC,
    HARD_MAX_FRAMES,
    MAX_AUDIO_DURATION_SEC,
    MAX_VIDEO_DURATION_SEC,
    MIN_AUDIO_DURATION_SEC,
    MIN_VIDEO_DURATION_SEC,
    TARGET_AUDIO_SR,
)
from utils.helpers import sanitize_error_message


@dataclass
class LoadedAudio:
    """Decoded mono audio waveform and metadata."""

    samples: np.ndarray
    sample_rate: int
    original_sample_rate: int
    original_channels: int
    duration_sec: float
    backend_used: str
    warnings: list[str]


@dataclass
class VideoMetadata:
    """Basic structural metadata extracted from a video container."""

    duration_sec: float
    fps: float
    frame_count: int
    width: int
    height: int
    has_audio_stream: bool
    codec: str


@dataclass
class SampledFrame:
    """Single video frame sampled at a specific timestamp."""

    frame_index: int
    timestamp_sec: float
    rgb_image: np.ndarray


@contextmanager
def secure_temp_media_file(data: bytes, suffix: str) -> Iterator[Path]:
    """Write uploaded bytes to an isolated temporary file and shred/delete on exit."""
    clean_suffix = suffix if suffix.startswith(".") else f".{suffix}"
    fd, raw_path = tempfile.mkstemp(prefix="tg_media_", suffix=clean_suffix)
    path = Path(raw_path)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        yield path
    finally:
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass


def _decode_audio_with_pyav(path: Path) -> tuple[np.ndarray, int, int]:
    """Decode audio stream (including MP3, M4A, OGG, or video audio tracks) using PyAV."""
    import av  # type: ignore

    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("No audio stream found inside media container.")

        stream = audio_streams[0]
        orig_sr = int(stream.sample_rate or TARGET_AUDIO_SR)
        orig_channels = int(stream.channels or 1)

        resampler = av.audio.resampler.AudioResampler(
            format="flt",
            layout="mono",
            rate=TARGET_AUDIO_SR,
        )

        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            resampled_frames = resampler.resample(frame)
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]
            for rf in resampled_frames:
                arr = rf.to_ndarray()
                if arr.ndim > 1:
                    arr = arr.reshape(-1)
                chunks.append(arr.astype(np.float32, copy=False))

        # Flush resampler
        for rf in resampler.resample(None):
            arr = rf.to_ndarray()
            if arr.ndim > 1:
                arr = arr.reshape(-1)
            chunks.append(arr.astype(np.float32, copy=False))

        if not chunks:
            raise ValueError("Audio stream decoded 0 samples.")

        waveform = np.concatenate(chunks).astype(np.float32, copy=False)
        return waveform, orig_sr, orig_channels


def load_audio_safe(path: Path, target_sr: int = TARGET_AUDIO_SR) -> LoadedAudio:
    """Safely load an audio file or extract audio from a video file into mono float32."""
    warnings: list[str] = []
    waveform: np.ndarray | None = None
    orig_sr = target_sr
    orig_channels = 1
    backend = "soundfile"

    # Attempt fast SoundFile decoding first for WAV/FLAC/OGG
    if path.suffix.lower() in {".wav", ".flac", ".ogg"}:
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            orig_sr = int(sr)
            orig_channels = int(data.shape[1])
            mono = np.mean(data, axis=1, dtype=np.float32)
            if orig_sr != target_sr:
                mono = librosa.resample(mono, orig_sr=orig_sr, target_sr=target_sr)
            waveform = mono.astype(np.float32, copy=False)
        except Exception:
            waveform = None

    # Fallback to PyAV (supports MP3, M4A, video audio tracks, and complex containers)
    if waveform is None:
        try:
            waveform, orig_sr, orig_channels = _decode_audio_with_pyav(path)
            backend = "pyav"
            if target_sr != TARGET_AUDIO_SR:
                waveform = librosa.resample(
                    waveform, orig_sr=TARGET_AUDIO_SR, target_sr=target_sr
                )
        except Exception as pyav_err:
            # Final fallback via librosa/audioread if available
            try:
                mono, sr = librosa.load(str(path), sr=target_sr, mono=True)
                waveform = mono.astype(np.float32, copy=False)
                orig_sr = int(sr)
                orig_channels = 1
                backend = "librosa"
            except Exception as lib_err:
                raise ValueError(
                    f"Unable to decode audio stream: {sanitize_error_message(pyav_err)} / "
                    f"{sanitize_error_message(lib_err)}"
                ) from lib_err

    if waveform is None or waveform.size == 0 or not np.all(np.isfinite(waveform)):
        raise ValueError("Decoded audio contains no finite samples.")

    duration_sec = float(len(waveform) / target_sr)
    if duration_sec < MIN_AUDIO_DURATION_SEC:
        raise ValueError(
            f"Audio clip is too short ({duration_sec:.2f}s). Minimum is {MIN_AUDIO_DURATION_SEC}s."
        )
    if duration_sec > MAX_AUDIO_DURATION_SEC:
        warnings.append(
            f"Audio duration ({duration_sec:.1f}s) exceeds {MAX_AUDIO_DURATION_SEC:.0f}s; "
            "analysis will focus on the first window budget."
        )

    peak = float(np.max(np.abs(waveform)))
    if peak < 1e-5:
        warnings.append("Audio waveform is near-silent (peak amplitude < 1e-5).")

    return LoadedAudio(
        samples=waveform,
        sample_rate=target_sr,
        original_sample_rate=orig_sr,
        original_channels=orig_channels,
        duration_sec=duration_sec,
        backend_used=backend,
        warnings=warnings,
    )


def extract_video_metadata(path: Path) -> VideoMetadata:
    """Inspect video container dimensions, frame count, FPS, codec, and audio presence."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open video file; container may be corrupted or unsupported.")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        codec = "".join(
            chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)
        ).strip("\x00 ") or "unknown"

        # Count frames manually if header metadata omitted frame count
        if frame_count <= 0:
            counted = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                counted += 1
                if counted > 30000:
                    break
            frame_count = counted

        if fps <= 0.0 or fps > 240.0:
            fps = 25.0

        duration_sec = float(frame_count / fps) if frame_count > 0 else 0.0
    finally:
        cap.release()

    if frame_count <= 0 or width <= 0 or height <= 0:
        raise ValueError("Video contains no readable frames or invalid frame dimensions.")

    if duration_sec < MIN_VIDEO_DURATION_SEC:
        raise ValueError(
            f"Video clip is too short ({duration_sec:.2f}s). Minimum is {MIN_VIDEO_DURATION_SEC}s."
        )

    has_audio = False
    try:
        import av  # type: ignore

        with av.open(str(path)) as container:
            has_audio = any(s.type == "audio" for s in container.streams)
    except Exception:
        has_audio = False

    return VideoMetadata(
        duration_sec=duration_sec,
        fps=fps,
        frame_count=frame_count,
        width=width,
        height=height,
        has_audio_stream=has_audio,
        codec=codec,
    )


def sample_video_frames(
    path: Path,
    metadata: VideoMetadata,
    interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> list[SampledFrame]:
    """Sample frames at regular time intervals up to a bounded frame budget."""
    bounded_max = max(1, min(int(max_frames), HARD_MAX_FRAMES))
    effective_duration = min(metadata.duration_sec, MAX_VIDEO_DURATION_SEC)
    step_sec = max(0.05, float(interval_sec))

    target_times = np.arange(0.0, effective_duration, step_sec)
    if len(target_times) == 0:
        target_times = np.array([0.0])
    if len(target_times) > bounded_max:
        indices = np.linspace(0, len(target_times) - 1, bounded_max, dtype=int)
        target_times = target_times[indices]

    target_indices = sorted(
        {
            min(max(0, int(round(t * metadata.fps))), max(0, metadata.frame_count - 1))
            for t in target_times
        }
    )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Unable to reopen video file for frame sampling.")

    sampled: list[SampledFrame] = []
    target_set = set(target_indices)
    max_target = target_indices[-1] if target_indices else 0

    try:
        idx = 0
        while idx <= max_target:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx in target_set:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                sampled.append(
                    SampledFrame(
                        frame_index=idx,
                        timestamp_sec=round(idx / metadata.fps, 3),
                        rgb_image=rgb,
                    )
                )
            idx += 1
    finally:
        cap.release()

    if not sampled:
        raise ValueError("Frame sampling produced 0 valid frames.")

    return sampled
