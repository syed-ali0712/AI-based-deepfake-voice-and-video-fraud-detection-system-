"""Audio Deepfake Detection UI page."""

from __future__ import annotations

import streamlit as st

from config import AUDIO_MODEL_CATALOG, DEFAULT_AUDIO_MODEL
from database.history_manager import HistoryManager
from modules.audio_detector import AudioAnalysisResult, analyze_audio_bytes
from modules.fusion_engine import FusionDecision, fuse_multimodal_evidence
from modules.report_generator import generate_pdf_report_bytes
from ui.common import render_banner, render_fusion_panel, render_privacy_notice
from utils.helpers import format_bytes, format_duration
from utils.plotting import (
    build_audio_features_fig,
    build_audio_spectrogram_fig,
    build_audio_waveform_fig,
    build_audio_windows_fig,
    render_audio_report_png,
)


def render_audio_page(history: HistoryManager) -> None:
    render_banner(
        "Audio Deepfake & Voice Cloning Detection",
        "Acoustic feature analysis combined with pretrained Wav2Vec2 synthetic speech detection.",
    )

    retain_media = render_privacy_notice()

    col_cfg1, col_cfg2, col_cfg3 = st.columns([2.2, 1, 1])
    with col_cfg1:
        model_options = list(AUDIO_MODEL_CATALOG.keys())
        selected_model = st.selectbox(
            "Pretrained Audio Model",
            model_options,
            index=model_options.index(DEFAULT_AUDIO_MODEL),
            format_func=lambda k: f"{AUDIO_MODEL_CATALOG[k]['display_name']} [{AUDIO_MODEL_CATALOG[k]['license']}]",
        )
    with col_cfg2:
        force_cpu = st.checkbox("Force CPU Inference", value=False, key="audio_force_cpu")
    with col_cfg3:
        run_ai = st.checkbox("Run AI Model", value=True, key="audio_run_ai")

    uploaded = st.file_uploader(
        "Upload Audio File (WAV, MP3, FLAC, OGG, M4A — max 50 MB)",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
        key="audio_uploader",
    )

    if uploaded is not None and st.button("Analyze Audio", type="primary", key="btn_analyze_audio"):
        raw_bytes = uploaded.getvalue()
        with st.spinner("Validating, extracting acoustic features, and running audio detection..."):
            audio_res = analyze_audio_bytes(
                filename=uploaded.name,
                data=raw_bytes,
                model_id=selected_model,
                force_cpu=force_cpu,
                run_ai_model=run_ai,
            )

        if audio_res.status == "failed":
            st.error(f"Analysis failed: {audio_res.error_message}")
            return

        decision = fuse_multimodal_evidence(audio_result=audio_res)
        audio_png = render_audio_report_png(audio_res)

        payload = {
            "mode": "audio",
            "audio": audio_res.to_summary_dict(),
            "fusion": decision.to_dict(),
        }
        history.save_analysis(
            analysis_id=audio_res.analysis_id,
            file_name=audio_res.file_name,
            file_type="audio",
            file_size_bytes=audio_res.file_size_bytes,
            sha256=audio_res.sha256,
            timestamp_utc=audio_res.timestamp_utc,
            models_used=[audio_res.model_id if audio_res.status == "completed" else "AcousticFallbackOnly"],
            result_category=decision.outcome,
            summary=decision.explanation,
            result_payload=payload,
            retain_media_bytes=raw_bytes if retain_media else None,
        )

        st.session_state["latest_audio_ui"] = {
            "audio_res": audio_res,
            "decision": decision,
            "audio_png": audio_png,
        }

    cached = st.session_state.get("latest_audio_ui")
    if cached:
        _display_audio_results(cached["audio_res"], cached["decision"], cached["audio_png"])


def _display_audio_results(
    res: AudioAnalysisResult,
    decision: FusionDecision,
    audio_png: bytes | None,
) -> None:
    st.markdown("---")
    render_fusion_panel(decision)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Status", res.status.replace("_", " ").title())
    m2.metric("Duration", format_duration(res.duration_sec))
    m3.metric("Sample Rate", f"{res.sample_rate_original} -> {res.sample_rate_processed} Hz")
    m4.metric("Device / Decoder", f"{res.device_used.upper()} / {res.backend_used}")

    st.markdown(
        f"<div class='tg-hash'><b>Analysis ID:</b> {res.analysis_id} &nbsp;|&nbsp; "
        f"<b>Size:</b> {format_bytes(res.file_size_bytes)} &nbsp;|&nbsp; "
        f"<b>SHA-256 (Traceability):</b> {res.sha256}</div>",
        unsafe_allow_html=True,
    )

    inf = res.model_inference
    st.markdown("### AI Model & Acoustic Findings")
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(f"**Model:** `{res.model_id}` ({res.model_license})")
        if inf and inf.available and inf.mean_fake_prob is not None:
            st.metric("Raw Mean Synthetic Score", f"{inf.mean_fake_prob:.1%}")
            st.caption(
                f"Predicted label: **{inf.predicted_label}** | Max window: {inf.max_fake_prob:.1%} | "
                f"Window std: {inf.std_fake_prob:.3f} | Mean entropy: {inf.mean_entropy:.3f}"
            )
        else:
            st.warning("AI model output unavailable; displaying measurable acoustic descriptors only.")
    with c_right:
        if res.features:
            f = res.features
            st.markdown(
                f"- **Spectral Centroid:** {f.spectral_centroid_mean:.1f} Hz (std {f.spectral_centroid_std:.1f})\n"
                f"- **Spectral Flatness:** {f.spectral_flatness_mean:.4f}\n"
                f"- **Zero-Crossing Rate:** {f.zcr_mean:.4f}\n"
                f"- **Pitch (F0):** {f.f0_mean_hz or 'N/A'} Hz (std {f.f0_std_hz or 'N/A'} Hz, voiced {f.voiced_ratio:.0%})\n"
                f"- **Active Speech Intervals:** {len(f.speech_intervals)} segment(s)"
            )

    if res.detected_indicators:
        st.markdown("#### Detected Indicators")
        for ind in res.detected_indicators:
            st.markdown(f"- {ind}")

    st.markdown("### Interactive Audio Visualizations")
    t1, t2, t3, t4 = st.tabs(["Waveform", "Mel Spectrogram", "Acoustic Features", "Model Windows"])
    with t1:
        st.plotly_chart(build_audio_waveform_fig(res), use_container_width=True)
    with t2:
        st.plotly_chart(build_audio_spectrogram_fig(res), use_container_width=True)
    with t3:
        st.plotly_chart(build_audio_features_fig(res), use_container_width=True)
    with t4:
        st.plotly_chart(build_audio_windows_fig(res), use_container_width=True)

    with st.expander("Important Limitations", expanded=True):
        for lim in res.limitations:
            st.markdown(f"- {lim}")

    pdf_bytes = generate_pdf_report_bytes(
        analysis_id=res.analysis_id,
        timestamp_utc=res.timestamp_utc,
        file_name=res.file_name,
        file_type="audio",
        file_size_bytes=res.file_size_bytes,
        sha256=res.sha256,
        models_used=[res.model_id if res.status == "completed" else "AcousticFallbackOnly"],
        final_assessment=decision.outcome,
        fusion_summary=decision.to_dict(),
        audio_summary=res.to_summary_dict(),
        audio_chart_png=audio_png,
    )
    st.download_button(
        label="Download Forensic PDF Report",
        data=pdf_bytes,
        file_name=f"TRUTHGUARD_{res.analysis_id}.pdf",
        mime="application/pdf",
        type="primary",
    )
