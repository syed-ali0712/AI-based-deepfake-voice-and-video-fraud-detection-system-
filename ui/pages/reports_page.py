"""Dedicated Reports Export UI page."""

from __future__ import annotations

import streamlit as st

from database.history_manager import HistoryManager
from ui.common import render_banner
from ui.pages.history_page import _pdf_from_history_record
from utils.helpers import format_bytes


def render_reports_page(history: HistoryManager) -> None:
    render_banner(
        "Forensic PDF Reports",
        "Generate and download standardized PDF forensic reports from completed analyses.",
    )

    records = history.list_analyses(limit=100)
    if not records:
        st.info(
            "No completed analyses are stored yet. Run an Audio, Video, or Audio-Video analysis first "
            "to generate a downloadable PDF report."
        )
        return

    labels = {
        r.analysis_id: f"{r.analysis_id} — {r.file_name} [{r.file_type.upper()}] ({r.result_category})"
        for r in records
    }
    selected_id = st.selectbox(
        "Select Completed Analysis",
        options=list(labels.keys()),
        format_func=lambda k: labels[k],
    )
    rec = history.get_analysis(selected_id)
    if rec is None:
        st.warning("Selected record could not be loaded.")
        return

    st.markdown(
        f"""
        <div class="tg-card">
            <b>Analysis ID:</b> {rec.analysis_id}<br/>
            <b>File Name:</b> {rec.file_name} ({format_bytes(rec.file_size_bytes)})<br/>
            <b>Timestamp (UTC):</b> {rec.timestamp_utc}<br/>
            <b>SHA-256:</b> <code>{rec.sha256}</code><br/>
            <b>Assessment:</b> {rec.result_category}<br/>
            <b>Models Used:</b> {', '.join(rec.models_used)}
        </div>
        """,
        unsafe_allow_html=True,
    )

    pdf_bytes = _pdf_from_history_record(rec)
    st.download_button(
        label="Generate & Download PDF Forensic Report",
        data=pdf_bytes,
        file_name=f"TRUTHGUARD_{rec.analysis_id}.pdf",
        mime="application/pdf",
        type="primary",
    )
