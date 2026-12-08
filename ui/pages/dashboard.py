"""Dashboard overview page for TRUTHGUARD AI."""

from __future__ import annotations

import streamlit as st

from database.history_manager import HistoryManager
from models.model_manager import get_model_manager
from ui.common import render_banner, render_kpi_card
from ui.styles import render_outcome_badge


def render_dashboard_page(history: HistoryManager) -> None:
    render_banner(
        "TRUTHGUARD AI — Operations Dashboard",
        "Real-time overview of deepfake voice, video, and multimodal forensic analyses.",
    )

    stats = history.get_dashboard_stats()
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Files Analysed", stats["total_files"], "Logged in local SQLite")
    with k2:
        render_kpi_card("Audio Files Analysed", stats["audio_files"], "Speech & voice-clone checks")
    with k3:
        render_kpi_card("Video / A-V Analysed", stats["video_files"], "Visual & multimodal checks")
    with k4:
        render_kpi_card("Potential Manipulations", stats["potential_manipulations"], "Flagged for review")
    with k5:
        render_kpi_card("Inconclusive Analyses", stats["inconclusive_count"], "Insufficient / conflicting evidence")

    st.markdown("### Recent Analysis Activity")
    recent = history.list_analyses(limit=10)
    if not recent:
        st.markdown(
            """
            <div class="tg-card">
                <div style="font-weight: 600; margin-bottom: 0.3rem;">No analyses recorded yet</div>
                <div style="color: #94A3B8; font-size: 0.9rem;">
                    All counters above start at zero with no fabricated metrics. Upload an audio or video
                    sample using the sidebar navigation (<b>Audio Deepfake Detection</b>,
                    <b>Video Deepfake Detection</b>, or <b>Audio-Video Analysis</b>) to begin.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for rec in recent:
            badge = render_outcome_badge(rec.result_category)
            st.markdown(
                f"""
                <div class="tg-card" style="padding: 0.85rem 1.05rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                        <div>
                            <b>{rec.file_name}</b>
                            <span style="color:#94A3B8; font-size:0.82rem; margin-left:0.5rem;">
                                [{rec.file_type.upper()}] • {rec.analysis_id} • {rec.timestamp_utc}
                            </span>
                        </div>
                        <div>{badge}</div>
                    </div>
                    <div style="color:#CBD5E1; font-size:0.86rem; margin-top:0.35rem;">{rec.summary}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Runtime Hardware & Model Readiness")
    hw = get_model_manager().get_hardware_profile()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="tg-card">
                <div class="tg-kpi-label">Compute Backend</div>
                <div style="font-size:1.05rem; font-weight:600; color:#10B981;">{hw.device.upper()}</div>
                <div class="tg-kpi-sub">PyTorch {hw.torch_version} • {hw.notes}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="tg-card">
                <div class="tg-kpi-label">Security & Traceability Posture</div>
                <div style="font-size:0.9rem; color:#E2E8F0;">
                    • Magic-byte + size validation enforced<br/>
                    • SHA-256 digest logged per upload (traceability only)<br/>
                    • Ephemeral temp files shredded after inference
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
