"""Interactive Plotly visualizations and deterministic Matplotlib figures for PDFs."""

from __future__ import annotations

import io
import os
from typing import Any

from config import DATA_DIR

_mpl_dir = DATA_DIR / "mpl_cache"
_mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from modules.audio_detector import AudioAnalysisResult
from modules.fusion_engine import FusionDecision
from modules.lipsync_detector import LipSyncAnalysisResult
from modules.video_detector import VideoAnalysisResult

_DARK_BG = "#0F172A"
_PAPER_BG = "#151E2E"
_GRID = "#24324A"
_TEXT = "#E2E8F0"
_EMERALD = "#10B981"
_CYAN = "#38BDF8"
_AMBER = "#F59E0B"
_RED = "#EF4444"


def _apply_dark_theme(fig: Any, title: str, height: int = 340) -> Any:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=_TEXT)),
        paper_bgcolor=_PAPER_BG,
        plot_bgcolor=_DARK_BG,
        font=dict(color=_TEXT, size=11),
        height=height,
        margin=dict(l=48, r=24, t=46, b=42),
        xaxis=dict(gridcolor=_GRID, zerolinecolor=_GRID),
        yaxis=dict(gridcolor=_GRID, zerolinecolor=_GRID),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def build_audio_waveform_fig(audio_res: AudioAnalysisResult) -> Any:
    """Plot actual decoded waveform + detected speech activity regions."""
    import plotly.graph_objects as go

    feat = audio_res.features
    fig = go.Figure()
    if feat is None or not feat.waveform_preview_t:
        return _apply_dark_theme(fig, "Audio Waveform (No Data)")

    fig.add_trace(
        go.Scatter(
            x=feat.waveform_preview_t,
            y=feat.waveform_preview_amp,
            mode="lines",
            name="Amplitude",
            line=dict(color=_EMERALD, width=1.1),
        )
    )
    for idx, (s, e) in enumerate(feat.speech_intervals):
        fig.add_vrect(
            x0=s,
            x1=e,
            fillcolor="rgba(56, 189, 248, 0.14)",
            line_width=0,
            annotation_text="Speech" if idx == 0 else None,
            annotation_position="top left",
        )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Normalized Amplitude")
    return _apply_dark_theme(fig, "Audio Waveform & Detected Speech Intervals", height=310)


def build_audio_spectrogram_fig(audio_res: AudioAnalysisResult) -> Any:
    """Plot Mel spectrogram (dB) computed from actual audio frames."""
    import plotly.graph_objects as go

    feat = audio_res.features
    fig = go.Figure()
    if feat is None or not feat.mel_spec_db:
        return _apply_dark_theme(fig, "Mel Spectrogram (No Data)")

    fig.add_trace(
        go.Heatmap(
            z=feat.mel_spec_db,
            x=feat.mel_times_sec,
            y=feat.mel_freqs_hz,
            colorscale="Viridis",
            colorbar=dict(title="dB"),
        )
    )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Frequency (Hz)")
    return _apply_dark_theme(fig, "Log-Mel Spectrogram", height=330)


def build_audio_features_fig(audio_res: AudioAnalysisResult) -> Any:
    """Plot spectral centroid, spectral flatness, and RMS energy over time."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    feat = audio_res.features
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=("Spectral Centroid (Hz) & RMS Energy", "Spectral Flatness & Zero-Crossing Rate"),
    )
    if feat is not None and feat.frame_times_sec:
        fig.add_trace(
            go.Scatter(
                x=feat.frame_times_sec,
                y=feat.spectral_centroid_series,
                name="Spectral Centroid (Hz)",
                line=dict(color=_CYAN, width=1.5),
            ),
            row=1,
            col=1,
        )
        rms_scaled = [v * 10000.0 for v in feat.rms_series]
        fig.add_trace(
            go.Scatter(
                x=feat.frame_times_sec,
                y=rms_scaled,
                name="RMS Energy (x1e4)",
                line=dict(color=_EMERALD, width=1.3),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=feat.frame_times_sec,
                y=feat.spectral_flatness_series,
                name="Spectral Flatness",
                line=dict(color=_AMBER, width=1.4),
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=feat.frame_times_sec,
                y=feat.zcr_series,
                name="Zero-Crossing Rate",
                line=dict(color="#A78BFA", width=1.2),
            ),
            row=2,
            col=1,
        )
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    return _apply_dark_theme(fig, "Acoustic Forensic Feature Trajectories", height=420)


def build_audio_windows_fig(audio_res: AudioAnalysisResult) -> Any:
    """Plot sliding-window AI model probabilities if available."""
    import plotly.graph_objects as go

    fig = go.Figure()
    inf = audio_res.model_inference
    if inf is None or not inf.available or not inf.window_predictions:
        return _apply_dark_theme(fig, "AI Window Predictions (Unavailable)", height=280)

    labels = [f"{w.start_sec:.1f}-{w.end_sec:.1f}s" for w in inf.window_predictions]
    fake_p = [w.fake_probability for w in inf.window_predictions]
    colors = [_RED if p >= 0.6 else (_AMBER if p >= 0.4 else _EMERALD) for p in fake_p]

    fig.add_trace(
        go.Bar(
            x=labels,
            y=fake_p,
            marker_color=colors,
            name="Fake Probability",
        )
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color=_AMBER, annotation_text="0.50 Threshold")
    fig.update_yaxes(range=[0, 1.05], title_text="Fake Score")
    fig.update_xaxes(title_text="Audio Window")
    return _apply_dark_theme(fig, "Window-Level Audio Detector Scores", height=300)


def build_video_timeline_fig(video_res: VideoAnalysisResult) -> Any:
    """Plot per-frame facial deepfake probabilities and suspicious frame markers."""
    import plotly.graph_objects as go

    fig = go.Figure()
    frames = video_res.frame_results
    if not frames:
        return _apply_dark_theme(fig, "Video Frame Analysis Timeline (No Data)")

    ts = [f.timestamp_sec for f in frames]
    scores = [f.max_fake_prob if f.max_fake_prob is not None else np.nan for f in frames]
    diffs = [f.inter_frame_diff if f.inter_frame_diff is not None else 0.0 for f in frames]

    fig.add_trace(
        go.Scatter(
            x=ts,
            y=scores,
            mode="lines+markers",
            name="Max Face Deepfake Score",
            line=dict(color=_CYAN, width=2),
            marker=dict(
                size=8,
                color=[
                    _RED if (s is not None and not np.isnan(s) and s >= 0.6) else _EMERALD
                    for s in scores
                ],
            ),
        )
    )

    suspicious = [f for f in frames if f.is_suspicious and f.max_fake_prob is not None]
    if suspicious:
        fig.add_trace(
            go.Scatter(
                x=[f.timestamp_sec for f in suspicious],
                y=[f.max_fake_prob for f in suspicious],
                mode="markers",
                name="Suspicious Frame (>=0.60)",
                marker=dict(color=_RED, size=12, symbol="diamond-open", line=dict(width=2)),
            )
        )

    # Normalized inter-frame difference for context
    max_d = max(diffs) if diffs and max(diffs) > 0 else 1.0
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=[round(d / max_d, 3) for d in diffs],
            mode="lines",
            name="Normalized Inter-Frame Diff",
            line=dict(color=_AMBER, width=1.2, dash="dot"),
        )
    )

    fig.add_hline(y=0.60, line_dash="dash", line_color=_RED, annotation_text="Suspicious Flag (0.60)")
    fig.update_xaxes(title_text="Video Timestamp (s)")
    fig.update_yaxes(range=[0, 1.08], title_text="Score / Normalized Diff")
    return _apply_dark_theme(fig, "Video Frame Deepfake & Temporal Difference Timeline", height=350)


def build_lipsync_timeline_fig(sync_res: LipSyncAnalysisResult) -> Any:
    """Plot normalized audio RMS speech envelope vs facial Mouth Aspect Ratio activity."""
    import plotly.graph_objects as go

    fig = go.Figure()
    if not sync_res.timeline_timestamps_sec:
        return _apply_dark_theme(fig, "Audio-Video Synchronization Timeline (Unavailable)", height=300)

    fig.add_trace(
        go.Scatter(
            x=sync_res.timeline_timestamps_sec,
            y=sync_res.audio_envelope_norm,
            mode="lines",
            name="Audio Speech Envelope (norm)",
            line=dict(color=_CYAN, width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sync_res.timeline_timestamps_sec,
            y=sync_res.mouth_activity_norm,
            mode="lines",
            name="Mouth Aperture Activity (norm)",
            line=dict(color=_EMERALD, width=2),
        )
    )
    fig.update_xaxes(title_text="Timestamp (s)")
    fig.update_yaxes(range=[0, 1.08], title_text="Normalized Activity")
    return _apply_dark_theme(
        fig,
        "Experimental Audio-Video Synchronization Timeline (Speech vs. Mouth Motion)",
        height=330,
    )


def build_fusion_summary_fig(decision: FusionDecision) -> Any:
    """Plot per-modality scores and effective fusion weights."""
    import plotly.graph_objects as go

    fig = go.Figure()
    avail = [c for c in decision.contributions if c.available and c.raw_manipulation_score is not None]
    if not avail:
        return _apply_dark_theme(fig, "Multimodal Evidence Summary (No Active Models)", height=280)

    names = [c.modality for c in avail]
    scores = [c.raw_manipulation_score for c in avail]
    weights = [c.effective_weight for c in avail]

    fig.add_trace(
        go.Bar(
            x=names,
            y=scores,
            name="Raw Manipulation Score",
            marker_color=[_RED if (s or 0) >= 0.62 else (_AMBER if (s or 0) > 0.35 else _EMERALD) for s in scores],
        )
    )
    fig.add_trace(
        go.Bar(
            x=names,
            y=weights,
            name="Effective Fusion Weight",
            marker_color=_CYAN,
        )
    )
    fig.update_yaxes(range=[0, 1.05], title_text="Value [0 - 1]")
    return _apply_dark_theme(fig, "Modality Score vs. Effective Fusion Weight", height=310)


def render_audio_report_png(audio_res: AudioAnalysisResult) -> bytes | None:
    """Render deterministic waveform + Mel spectrogram PNG bytes for ReportLab PDF."""
    feat = audio_res.features
    if feat is None or not feat.waveform_preview_t:
        return None

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.2), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    axes[0].plot(feat.waveform_preview_t, feat.waveform_preview_amp, color="#059669", linewidth=0.8)
    axes[0].set_title("Audio Waveform", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Amplitude", fontsize=8)
    axes[0].grid(True, alpha=0.25)

    mel_arr = np.asarray(feat.mel_spec_db, dtype=np.float32)
    axes[1].imshow(
        mel_arr,
        aspect="auto",
        origin="lower",
        extent=[
            feat.mel_times_sec[0] if feat.mel_times_sec else 0.0,
            feat.mel_times_sec[-1] if feat.mel_times_sec else audio_res.duration_sec,
            feat.mel_freqs_hz[0] if feat.mel_freqs_hz else 0.0,
            feat.mel_freqs_hz[-1] if feat.mel_freqs_hz else 8000.0,
        ],
        cmap="viridis",
    )
    axes[1].set_title("Log-Mel Spectrogram", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Time (s)", fontsize=8)
    axes[1].set_ylabel("Frequency (Hz)", fontsize=8)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def render_video_timeline_png(video_res: VideoAnalysisResult) -> bytes | None:
    """Render deterministic frame-score timeline PNG bytes for ReportLab PDF."""
    frames = [f for f in video_res.frame_results if f.max_fake_prob is not None]
    if not frames:
        return None

    ts = [f.timestamp_sec for f in frames]
    scores = [f.max_fake_prob for f in frames]

    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=150)
    ax.plot(ts, scores, marker="o", markersize=4, color="#0284C7", linewidth=1.6, label="Max Face Deepfake Score")
    ax.axhline(0.60, color="#DC2626", linestyle="--", linewidth=1.1, label="Suspicious Threshold (0.60)")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Timestamp (s)", fontsize=8)
    ax.set_ylabel("Deepfake Score", fontsize=8)
    ax.set_title("Frame-Level Face Deepfake Score Timeline", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
