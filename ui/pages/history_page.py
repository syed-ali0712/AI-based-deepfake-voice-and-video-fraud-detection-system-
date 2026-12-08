"""SQLite Analysis History management UI page."""

from __future__ import annotations

import streamlit as st

from config import (
    OUTCOME_AUTHENTIC_INDICATORS,
    OUTCOME_INCONCLUSIVE,
    OUTCOME_MANIPULATED,
)
from database.history_manager import HistoryManager, HistoryRecord
from modules.report_generator import generate_pdf_report_bytes
from ui.common import render_banner
from ui.styles import render_outcome_badge
from utils.helpers import format_bytes


def _pdf_from_history_record(rec: HistoryRecord) -> bytes:
    payload = rec.result_payload or {}
    video_sum = payload.get("video")
    susp_snaps: list[tuple[float, str]] = []
    if isinstance(video_sum, dict):
        for fr in video_sum.get("frame_results", []):
            if fr.get("is_suspicious") and fr.get("annotated_thumbnail_b64"):
                susp_snaps.append((float(fr["timestamp_sec"]), fr["annotated_thumbnail_b64"]))

    return generate_pdf_report_bytes(
        analysis_id=rec.analysis_id,
        timestamp_utc=rec.timestamp_utc,
        file_name=rec.file_name,
        file_type=rec.file_type,
        file_size_bytes=rec.file_size_bytes,
        sha256=rec.sha256,
        models_used=rec.models_used,
        final_assessment=rec.result_category,
        fusion_summary=payload.get("fusion"),
        audio_summary=payload.get("audio"),
        video_summary=video_sum,
        lipsync_summary=payload.get("lipsync"),
        suspicious_frame_b64_list=susp_snaps or None,
    )


def render_history_page(history: HistoryManager) -> None:
    render_banner(
        "Analysis History & Audit Log",
        "Inspect previous forensic runs, reopen PDF reports, filter records, or purge entries.",
    )

    f1, f2 = st.columns(2)
    with f1:
        type_filter = st.selectbox(
            "Filter by Media Type",
            ["All", "audio", "video", "audiovideo"],
            key="hist_type_filter",
        )
    with f2:
        result_filter = st.selectbox(
            "Filter by Outcome",
            [
                "All",
                OUTCOME_MANIPULATED,
                OUTCOME_AUTHENTIC_INDICATORS,
                OUTCOME_INCONCLUSIVE,
            ],
            key="hist_result_filter",
        )

    records = history.list_analyses(
        file_type=type_filter,
        result_category=result_filter,
        limit=200,
    )

    if not records:
        st.info("No matching analysis records found in the local SQLite database.")
        return

    st.caption(f"Showing {len(records)} recorded analysis entry/entries.")
    for rec in records:
        with st.container():
            badge = render_outcome_badge(rec.result_category)
            st.markdown(
                f"""
                <div class="tg-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                        <div>
                            <b>{rec.file_name}</b>
                            <span style="color:#94A3B8; font-size:0.82rem; margin-left:0.45rem;">
                                [{rec.file_type.upper()}] • {format_bytes(rec.file_size_bytes)} • {rec.timestamp_utc}
                            </span>
                        </div>
                        <div>{badge}</div>
                    </div>
                    <div style="color:#CBD5E1; font-size:0.86rem; margin:0.4rem 0;">{rec.summary}</div>
                    <div style="color:#94A3B8; font-size:0.78rem;">
                        <b>ID:</b> {rec.analysis_id} &nbsp;|&nbsp;
                        <b>SHA-256:</b> <code>{rec.sha256[:16]}...</code> &nbsp;|&nbsp;
                        <b>Models:</b> {', '.join(rec.models_used)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            b1, b2, b3 = st.columns([1.2, 1.2, 3.0])
            with b1:
                pdf_data = _pdf_from_history_record(rec)
                st.download_button(
                    "Download PDF",
                    data=pdf_data,
                    file_name=f"TRUTHGUARD_{rec.analysis_id}.pdf",
                    mime="application/pdf",
                    key=f"dl_{rec.analysis_id}",
                )
            with b2:
                if st.button("Delete Entry", key=f"del_{rec.analysis_id}"):
                    history.delete_analysis(rec.analysis_id)
                    st.rerun()
            with b3:
                with st.expander("View Stored Forensic JSON"):
                    st.json(rec.result_payload)
