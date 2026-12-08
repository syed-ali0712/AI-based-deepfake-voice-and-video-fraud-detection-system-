"""Video Deepfake Detection UI page."""

from __future__ import annotations

import base64

import streamlit as st

from config import DEFAULT_MAX_FRAMES, DEFAULT_SAMPLE_INTERVAL_SEC, DEFAULT_VIDEO_MODEL, VIDEO_MODEL_CATALOG
from database.history_manager import HistoryManager
from modules.fusion_engine import FusionDecision, fuse_multimodal_evidence
from modules.report_generator import generate_pdf_report_bytes
from modules.video_detector import VideoAnalysisResult, analyze_video_bytes
from ui.common import render_banner, render_fusion_panel, render_privacy_notice
from utils.helpers import format_bytes, format_duration
from utils.plotting import build_video_timeline_fig, render_video_timeline_png


def render_video_page(history: HistoryManager) -> None:
    render_banner(
        "Video Deepfake & Face Manipulation Detection",
        "Frame sampling, face detection/cropping, ViT face classification, and temporal inspection.",
    )

    retain_media = render_privacy_notice()

    c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1])
    with c1:
        model_opts = list(VIDEO_MODEL_CATALOG.keys())
        selected_model = st.selectbox(
            "Pretrained Video Face Model",
            model_opts,
            index=model_opts.index(DEFAULT_VIDEO_MODEL),
            format_func=lambda k: f"{VIDEO_MODEL_CATALOG[k]['display_name']} [{VIDEO_MODEL_CATALOG[k]['license']}]",
        )
    with c2:
        sample_interval = st.number_input(
            "Sample Interval (s)", min_value=0.1, max_value=5.0, value=DEFAULT_SAMPLE_INTERVAL_SEC, step=0.1
        )
    with c3:
        max_frames = st.number_input(
            "Max Frames", min_value=4, max_value=60, value=DEFAULT_MAX_FRAMES, step=4
        )
    with c4:
        force_cpu = st.checkbox("Force CPU", value=False, key="video_force_cpu")
        run_ai = st.checkbox("Run AI Model", value=True, key="video_run_ai")

    uploaded = st.file_uploader(
        "Upload Video File (MP4, AVI, MOV, MKV — max 200 MB)",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader",
    )

    if uploaded is not None and st.button("Analyze Video", type="primary", key="btn_analyze_video"):
        raw_bytes = uploaded.getvalue()
        with st.spinner("Extracting frames, detecting faces, and running ViT deepfake inference..."):
            vid_res = analyze_video_bytes(
                filename=uploaded.name,
                data=raw_bytes,
                model_id=selected_model,
                sample_interval_sec=float(sample_interval),
                max_frames=int(max_frames),
                force_cpu=force_cpu,
                run_ai_model=run_ai,
            )

        if vid_res.status == "failed":
            st.error(f"Analysis failed: {vid_res.error_message}")
            return

        decision = fuse_multimodal_evidence(video_result=vid_res)
        timeline_png = render_video_timeline_png(vid_res)

        payload = {
            "mode": "video",
            "video": vid_res.to_summary_dict(),
            "fusion": decision.to_dict(),
        }
        history.save_analysis(
            analysis_id=vid_res.analysis_id,
            file_name=vid_res.file_name,
            file_type="video",
            file_size_bytes=vid_res.file_size_bytes,
            sha256=vid_res.sha256,
            timestamp_utc=vid_res.timestamp_utc,
            models_used=[vid_res.model_id if vid_res.status == "completed" else vid_res.face_detector_backend],
            result_category=decision.outcome,
            summary=decision.explanation,
            result_payload=payload,
            retain_media_bytes=raw_bytes if retain_media else None,
        )

        st.session_state["latest_video_ui"] = {
            "vid_res": vid_res,
            "decision": decision,
            "timeline_png": timeline_png,
        }

    cached = st.session_state.get("latest_video_ui")
    if cached:
        _display_video_results(cached["vid_res"], cached["decision"], cached["timeline_png"])


def _display_video_results(
    res: VideoAnalysisResult,
    decision: FusionDecision,
    timeline_png: bytes | None,
) -> None:
    st.markdown("---")
    render_fusion_panel(decision)

    meta = res.metadata
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Duration", format_duration(meta.duration_sec if meta else 0.0))
    m2.metric("Total Frames", meta.frame_count if meta else 0)
    m3.metric("Frames Analysed", res.frames_analysed)
    m4.metric("Frames With Faces", res.frames_with_faces)
    m5.metric("Suspicious Frames", len(res.suspicious_timestamps))

    st.markdown(
        f"<div class='tg-hash'><b>Analysis ID:</b> {res.analysis_id} &nbsp;|&nbsp; "
        f"<b>Size:</b> {format_bytes(res.file_size_bytes)} &nbsp;|&nbsp; "
        f"<b>Face Detector:</b> {res.face_detector_backend} &nbsp;|&nbsp; "
        f"<b>SHA-256:</b> {res.sha256}</div>",
        unsafe_allow_html=True,
    )

    if res.detected_indicators:
        st.markdown("### Detected Visual Indicators")
        for ind in res.detected_indicators:
            st.markdown(f"- {ind}")

    st.plotly_chart(build_video_timeline_fig(res), use_container_width=True)

    # Interactive Frame Inspector
    if res.frame_results:
        st.markdown("### Frame-Level Visual Evidence Inspector")
        idx_sel = st.slider(
            "Select Sampled Frame to Inspect",
            min_value=0,
            max_value=len(res.frame_results) - 1,
            value=0,
            key="vid_frame_inspector",
        )
        fr = res.frame_results[idx_sel]
        fc1, fc2 = st.columns([1.4, 1.0])
        with fc1:
            if fr.annotated_thumbnail_b64:
                st.image(
                    base64.b64decode(fr.annotated_thumbnail_b64),
                    caption=f"Frame #{fr.frame_index} @ {fr.timestamp_sec:.2f}s (Faces: {fr.faces_detected})",
                    use_container_width=True,
                )
        with fc2:
            st.markdown(
                f"**Timestamp:** `{fr.timestamp_sec:.2f}s` (Frame `{fr.frame_index}`)\n\n"
                f"**Faces Detected:** `{fr.faces_detected}`\n\n"
                f"**Max Deepfake Score:** `{f'{fr.max_fake_prob:.1%}' if fr.max_fake_prob is not None else 'N/A'}`\n\n"
                f"**Entropy:** `{fr.entropy if fr.entropy is not None else 'N/A'}`\n\n"
                f"**Inter-Frame Diff:** `{fr.inter_frame_diff if fr.inter_frame_diff is not None else 'N/A'}`\n\n"
                f"**EAR / MAR:** `{fr.ear or 'N/A'}` / `{fr.mar or 'N/A'}`\n\n"
                f"**Boundary Sharpness Ratio:** `{fr.boundary_sharpness_ratio or 'N/A'}`\n\n"
                f"**Face/BG Luma Delta:** `{fr.face_bg_luma_delta or 'N/A'}`"
            )
            if fr.primary_face_crop_b64:
                st.image(
                    base64.b64decode(fr.primary_face_crop_b64),
                    caption="Highest-risk 224x224 face crop",
                    width=180,
                )

    with st.expander("Important Limitations", expanded=True):
        for lim in res.limitations:
            st.markdown(f"- {lim}")

    susp_snaps = [
        (f.timestamp_sec, f.annotated_thumbnail_b64)
        for f in res.frame_results
        if f.is_suspicious and f.annotated_thumbnail_b64
    ]
    pdf_bytes = generate_pdf_report_bytes(
        analysis_id=res.analysis_id,
        timestamp_utc=res.timestamp_utc,
        file_name=res.file_name,
        file_type="video",
        file_size_bytes=res.file_size_bytes,
        sha256=res.sha256,
        models_used=[res.model_id if res.status == "completed" else res.face_detector_backend],
        final_assessment=decision.outcome,
        fusion_summary=decision.to_dict(),
        video_summary=res.to_summary_dict(),
        video_chart_png=timeline_png,
        suspicious_frame_b64_list=susp_snaps,
    )
    st.download_button(
        label="Download Forensic PDF Report",
        data=pdf_bytes,
        file_name=f"TRUTHGUARD_{res.analysis_id}.pdf",
        mime="application/pdf",
        type="primary",
    )
