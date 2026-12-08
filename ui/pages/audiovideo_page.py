"""Multimodal Audio-Video & Lip-Sync Analysis UI page."""

from __future__ import annotations

import streamlit as st

from config import (
    AUDIO_MODEL_CATALOG,
    DEFAULT_AUDIO_MODEL,
    DEFAULT_MAX_FRAMES,
    DEFAULT_SAMPLE_INTERVAL_SEC,
    DEFAULT_VIDEO_MODEL,
    VIDEO_MODEL_CATALOG,
)
from database.history_manager import HistoryManager
from modules.audio_detector import AudioAnalysisResult, analyze_audio_file_path
from modules.fusion_engine import fuse_multimodal_evidence
from modules.lipsync_detector import analyze_lipsync_from_path
from modules.report_generator import generate_pdf_report_bytes
from modules.video_detector import analyze_video_file_path
from modules.file_validator import validate_uploaded_bytes
from ui.common import render_banner, render_fusion_panel, render_privacy_notice
from utils.helpers import format_bytes, format_duration, generate_analysis_id, utc_now_iso
from utils.plotting import (
    build_audio_spectrogram_fig,
    build_audio_waveform_fig,
    build_fusion_summary_fig,
    build_lipsync_timeline_fig,
    build_video_timeline_fig,
    render_audio_report_png,
    render_video_timeline_png,
)
from utils.preprocessing import secure_temp_media_file


def render_audiovideo_page(history: HistoryManager) -> None:
    render_banner(
        "Multimodal Audio-Video & Lip-Sync Analysis",
        "Combined speech deepfake detection, facial manipulation analysis, experimental lip-sync alignment, and uncertainty-aware fusion.",
    )

    retain_media = render_privacy_notice()

    c1, c2 = st.columns(2)
    with c1:
        a_opts = list(AUDIO_MODEL_CATALOG.keys())
        sel_audio_model = st.selectbox(
            "Audio Deepfake Model",
            a_opts,
            index=a_opts.index(DEFAULT_AUDIO_MODEL),
            format_func=lambda k: AUDIO_MODEL_CATALOG[k]["display_name"],
            key="av_audio_model",
        )
    with c2:
        v_opts = list(VIDEO_MODEL_CATALOG.keys())
        sel_video_model = st.selectbox(
            "Video Face Deepfake Model",
            v_opts,
            index=v_opts.index(DEFAULT_VIDEO_MODEL),
            format_func=lambda k: VIDEO_MODEL_CATALOG[k]["display_name"],
            key="av_video_model",
        )

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        sample_interval = st.number_input(
            "Video Sample Interval (s)", 0.1, 5.0, DEFAULT_SAMPLE_INTERVAL_SEC, 0.1, key="av_interval"
        )
    with p2:
        max_frames = st.number_input("Max Video Frames", 4, 60, DEFAULT_MAX_FRAMES, 4, key="av_max_frames")
    with p3:
        force_cpu = st.checkbox("Force CPU", value=False, key="av_force_cpu")
    with p4:
        run_ai = st.checkbox("Run AI Models", value=True, key="av_run_ai")

    uploaded = st.file_uploader(
        "Upload Video with Audio (MP4, AVI, MOV, MKV — max 200 MB)",
        type=["mp4", "avi", "mov", "mkv"],
        key="av_uploader",
    )

    if uploaded is not None and st.button("Run Multimodal Analysis", type="primary", key="btn_analyze_av"):
        raw_bytes = uploaded.getvalue()
        validation = validate_uploaded_bytes(uploaded.name, raw_bytes, expected_kind="video")
        if not validation.is_valid:
            st.error(f"Validation failed: {validation.error_message}")
            return

        aid = generate_analysis_id()
        ts = utc_now_iso()

        with st.spinner("Running video face detection, audio stream extraction, experimental lip-sync, and evidence fusion..."):
            with secure_temp_media_file(raw_bytes, validation.extension) as temp_path:
                vid_res = analyze_video_file_path(
                    file_path=temp_path,
                    display_name=validation.sanitized_name,
                    file_size_bytes=validation.size_bytes,
                    sha256=validation.sha256 or "",
                    model_id=sel_video_model,
                    sample_interval_sec=float(sample_interval),
                    max_frames=int(max_frames),
                    force_cpu=force_cpu,
                    run_ai_model=run_ai,
                    analysis_id=aid,
                    timestamp_utc=ts,
                    extra_warnings=validation.warnings,
                )
                if vid_res.status == "failed":
                    st.error(f"Video processing failed: {vid_res.error_message}")
                    return

                audio_res: AudioAnalysisResult | None = None
                if vid_res.metadata and vid_res.metadata.has_audio_stream:
                    audio_res = analyze_audio_file_path(
                        file_path=temp_path,
                        display_name=validation.sanitized_name,
                        file_size_bytes=validation.size_bytes,
                        sha256=validation.sha256 or "",
                        model_id=sel_audio_model,
                        force_cpu=force_cpu,
                        run_ai_model=run_ai,
                        analysis_id=aid,
                        timestamp_utc=ts,
                    )
                    if audio_res.status == "failed":
                        audio_res = None

                lipsync_res = analyze_lipsync_from_path(temp_path)

        decision = fuse_multimodal_evidence(
            audio_result=audio_res,
            video_result=vid_res,
            lipsync_result=lipsync_res,
        )

        models_used = []
        if audio_res and audio_res.status == "completed":
            models_used.append(audio_res.model_id)
        if vid_res.status == "completed":
            models_used.append(vid_res.model_id)
        if lipsync_res.status == "completed":
            models_used.append("Experimental-MAR-RMS-Sync")
        if not models_used:
            models_used = [vid_res.face_detector_backend]

        audio_png = render_audio_report_png(audio_res) if audio_res else None
        video_png = render_video_timeline_png(vid_res)

        payload = {
            "mode": "audiovideo",
            "audio": audio_res.to_summary_dict() if audio_res else None,
            "video": vid_res.to_summary_dict(),
            "lipsync": lipsync_res.to_summary_dict(),
            "fusion": decision.to_dict(),
        }
        history.save_analysis(
            analysis_id=aid,
            file_name=validation.sanitized_name,
            file_type="audiovideo",
            file_size_bytes=validation.size_bytes,
            sha256=validation.sha256 or "",
            timestamp_utc=ts,
            models_used=models_used,
            result_category=decision.outcome,
            summary=decision.explanation,
            result_payload=payload,
            retain_media_bytes=raw_bytes if retain_media else None,
        )

        st.session_state["latest_av_ui"] = {
            "aid": aid,
            "ts": ts,
            "file_name": validation.sanitized_name,
            "size_bytes": validation.size_bytes,
            "sha256": validation.sha256 or "",
            "models_used": models_used,
            "audio_res": audio_res,
            "vid_res": vid_res,
            "lipsync_res": lipsync_res,
            "decision": decision,
            "audio_png": audio_png,
            "video_png": video_png,
        }

    cached = st.session_state.get("latest_av_ui")
    if cached:
        st.markdown("---")
        render_fusion_panel(cached["decision"])
        st.markdown(
            f"<div class='tg-hash'><b>Analysis ID:</b> {cached['aid']} &nbsp;|&nbsp; "
            f"<b>Size:</b> {format_bytes(cached['size_bytes'])} &nbsp;|&nbsp; "
            f"<b>SHA-256:</b> {cached['sha256']}</div>",
            unsafe_allow_html=True,
        )

        st.plotly_chart(build_fusion_summary_fig(cached["decision"]), use_container_width=True)

        tab_sync, tab_vid, tab_aud = st.tabs(
            ["Experimental Lip-Sync", "Video Face Timeline", "Audio Track Analysis"]
        )
        with tab_sync:
            ls = cached["lipsync_res"]
            st.warning(
                "**Experimental Notice:** Lip-sync synchronization currently uses MediaPipe Mouth Aspect Ratio (MAR) "
                "vs. audio RMS speech envelope correlation. It is **not** a validated neural SyncNet classifier."
            )
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Audio Duration", format_duration(ls.audio_duration_sec))
            s2.metric("Video Duration", format_duration(ls.video_duration_sec))
            s3.metric("Zero-Lag Corr (r)", f"{ls.zero_lag_correlation:.2f}" if ls.zero_lag_correlation is not None else "N/A")
            s4.metric("Best Lag Offset", f"{ls.best_lag_sec:+.2f}s" if ls.best_lag_sec is not None else "N/A")
            st.markdown(f"**Status:** {ls.sync_status_label} — _{ls.confidence_note}_")
            st.markdown(
                f"- **Detected Speech Intervals:** {ls.speech_intervals or 'None'}\n"
                f"- **Detected Mouth Movement Intervals:** {ls.mouth_movement_intervals or 'None'}"
            )
            st.plotly_chart(build_lipsync_timeline_fig(ls), use_container_width=True)

        with tab_vid:
            vr = cached["vid_res"]
            st.plotly_chart(build_video_timeline_fig(vr), use_container_width=True)
            for ind in vr.detected_indicators:
                st.markdown(f"- {ind}")

        with tab_aud:
            ar = cached["audio_res"]
            if ar is None:
                st.info("This video has no readable audio stream; fusion relied on visual evidence only.")
            else:
                st.plotly_chart(build_audio_waveform_fig(ar), use_container_width=True)
                st.plotly_chart(build_audio_spectrogram_fig(ar), use_container_width=True)
                for ind in ar.detected_indicators:
                    st.markdown(f"- {ind}")

        vr = cached["vid_res"]
        ar = cached["audio_res"]
        ls = cached["lipsync_res"]
        susp_snaps = [
            (f.timestamp_sec, f.annotated_thumbnail_b64)
            for f in vr.frame_results
            if f.is_suspicious and f.annotated_thumbnail_b64
        ]
        pdf_bytes = generate_pdf_report_bytes(
            analysis_id=cached["aid"],
            timestamp_utc=cached["ts"],
            file_name=cached["file_name"],
            file_type="audiovideo",
            file_size_bytes=cached["size_bytes"],
            sha256=cached["sha256"],
            models_used=cached["models_used"],
            final_assessment=cached["decision"].outcome,
            fusion_summary=cached["decision"].to_dict(),
            audio_summary=ar.to_summary_dict() if ar else None,
            video_summary=vr.to_summary_dict(),
            lipsync_summary=ls.to_summary_dict(),
            audio_chart_png=cached["audio_png"],
            video_chart_png=cached["video_png"],
            suspicious_frame_b64_list=susp_snaps,
        )
        st.download_button(
            label="Download Multimodal Forensic PDF Report",
            data=pdf_bytes,
            file_name=f"TRUTHGUARD_{cached['aid']}.pdf",
            mime="application/pdf",
            type="primary",
        )
