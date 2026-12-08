"""Shared UI components for TRUTHGUARD AI pages."""

from __future__ import annotations

import streamlit as st

from config import LEGAL_DISCLAIMER
from modules.fusion_engine import FusionDecision
from ui.styles import render_outcome_badge


def render_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="tg-banner">
            <div class="tg-banner-title">{title}</div>
            <div class="tg-banner-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str | int, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="tg-card tg-card-accent">
            <div class="tg-kpi-label">{label}</div>
            <div class="tg-kpi-value">{value}</div>
            <div class="tg-kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_privacy_notice() -> bool:
    """Display privacy/retention notice and return whether user explicitly opts in to retention."""
    st.info(
        "**Security & Privacy Notice:** Uploaded media is validated by magic-byte signature, "
        "hashed with SHA-256 for report traceability, processed in isolated temporary files, and "
        "deleted immediately after analysis. Raw media is **not** stored permanently unless you "
        "explicitly enable retention below."
    )
    return st.checkbox(
        "Opt-in: Retain uploaded media file locally inside data/retained_media/ for this case",
        value=False,
        help="Disabled by default. Only metadata, SHA-256 hash, and summary metrics are stored in SQLite.",
    )


def render_fusion_panel(decision: FusionDecision) -> None:
    """Render the multimodal evidence fusion verdict, audit table, and disclaimers."""
    badge = render_outcome_badge(decision.outcome)
    st.markdown(
        f"""
        <div class="tg-card">
            <div class="tg-kpi-label">Multimodal Evidence Assessment</div>
            <div style="margin: 0.35rem 0 0.6rem 0;">{badge}</div>
            <div style="font-size: 0.92rem; color: #E2E8F0; line-height: 1.5;">
                {decision.explanation}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Internal Evidence Index",
        f"{decision.evidence_index:.2f}" if decision.evidence_index is not None else "N/A",
        help="Weighted internal aggregation index (0-1); NOT a calibrated probability.",
    )
    c2.metric("Uncertainty Level", decision.uncertainty_level)
    c3.metric("Cross-Modal Conflict", "Detected" if decision.conflict_detected else "None")

    if decision.conflict_detected and decision.conflict_summary:
        st.warning(f"**Conflict Analysis:** {decision.conflict_summary}")

    if decision.contributions:
        with st.expander("Evidence Fusion Audit Table", expanded=False):
            rows = [
                {
                    "Modality": c.modality,
                    "Available": "Yes" if c.available else "No",
                    "Raw Score": f"{c.raw_manipulation_score:.3f}" if c.raw_manipulation_score is not None else "N/A",
                    "Base Reliability": f"{c.reliability_weight:.2f}",
                    "Effective Weight": f"{c.effective_weight:.3f}",
                    "Uncertainty": f"{c.uncertainty:.2f}" if c.uncertainty is not None else "N/A",
                    "Direction": c.signal_direction,
                    "Notes": c.notes,
                }
                for c in decision.contributions
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

    st.caption(f"**Investigative Notice:** {LEGAL_DISCLAIMER}")
