"""Synthetic media fixtures for unit and integration testing (no fabricated labels)."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest


def make_wav_bytes(duration_sec: float = 2.0, sample_rate: int = 16000, freq_hz: float = 220.0) -> bytes:
    """Synthesize a clean mono PCM16 WAV test signal (speech-like modulated tone)."""
    n_samples = int(duration_sec * sample_rate)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
    # Amplitude-modulated multi-harmonic tone so pitch/VAD/spectral features are non-trivial
    envelope = 0.5 * (1.0 + np.sin(2.0 * np.pi * 2.5 * t))
    sig = envelope * (
        0.55 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
    )
    pcm = np.clip(sig * 28000.0, -32767, 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def make_mp4_bytes(
    tmp_path: Path,
    *,
    duration_sec: float = 1.5,
    fps: float = 10.0,
    width: int = 240,
    height: int = 180,
    with_audio: bool = False,
) -> bytes:
    """Generate a valid MP4 container (H.264/mp4v via OpenCV, optionally muxed with audio via PyAV)."""
    video_only = tmp_path / "temp_vid.mp4"
    n_frames = max(2, int(round(duration_sec * fps)))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_only), fourcc, fps, (width, height))
    assert writer.isOpened(), "OpenCV VideoWriter failed to open mp4v"
    for idx in range(n_frames):
        frame = np.full((height, width, 3), 30, dtype=np.uint8)
        cx = int(40 + (idx * 8) % (width - 80))
        cv2.circle(frame, (cx, height // 2), 25, (16, 185, 129), -1)
        writer.write(frame)
    writer.release()

    if not with_audio:
        return video_only.read_bytes()

    import av  # type: ignore

    muxed_path = tmp_path / "temp_muxed.mp4"
    sr = 16000
    n_samples = int(duration_sec * sr)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False, dtype=np.float32)
    audio_sig = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    with av.open(str(muxed_path), mode="w") as out_c:
        v_stream = out_c.add_stream("mpeg4", rate=int(fps))
        v_stream.width = width
        v_stream.height = height
        v_stream.pix_fmt = "yuv420p"

        a_stream = out_c.add_stream("aac", rate=sr)
        a_stream.layout = "mono"

        cap = cv2.VideoCapture(str(video_only))
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            av_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for pkt in v_stream.encode(av_frame):
                out_c.mux(pkt)
        cap.release()
        for pkt in v_stream.encode():
            out_c.mux(pkt)

        # Encode audio in 1024-sample chunks
        chunk_sz = 1024
        for start in range(0, len(audio_sig), chunk_sz):
            chunk = audio_sig[start : start + chunk_sz]
            if len(chunk) < chunk_sz:
                chunk = np.pad(chunk, (0, chunk_sz - len(chunk)))
            af = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="fltp", layout="mono")
            af.sample_rate = sr
            for pkt in a_stream.encode(af):
                out_c.mux(pkt)
        for pkt in a_stream.encode():
            out_c.mux(pkt)

    return muxed_path.read_bytes()


@pytest.fixture
def valid_wav_bytes() -> bytes:
    return make_wav_bytes(duration_sec=2.0)


@pytest.fixture
def short_wav_bytes() -> bytes:
    return make_wav_bytes(duration_sec=0.2)
