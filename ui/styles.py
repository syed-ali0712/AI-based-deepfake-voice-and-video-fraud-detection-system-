"""Cybersecurity-themed dark navy/charcoal UI styling for TRUTHGUARD AI."""

from __future__ import annotations

import streamlit as st

PALETTE = {
    "bg_primary": "#0A0F1C",
    "bg_secondary": "#111827",
    "bg_card": "#151E2E",
    "border": "#24324A",
    "accent": "#10B981",
    "accent_soft": "rgba(16, 185, 129, 0.14)",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "warn": "#F59E0B",
    "danger": "#EF4444",
    "info": "#38BDF8",
}


def inject_custom_css() -> None:
    """Apply clean, subtle cybersecurity dashboard styling."""
    st.markdown(
        f"""
        <style>
        /* Main application canvas */
        .stApp {{
            background-color: {PALETTE["bg_primary"]};
            color: {PALETTE["text_primary"]};
        }}

        section[data-testid="stSidebar"] {{
            background-color: {PALETTE["bg_secondary"]};
            border-right: 1px solid {PALETTE["border"]};
        }}

        /* Typography */
        h1, h2, h3, h4 {{
            color: {PALETTE["text_primary"]};
            letter-spacing: -0.01em;
        }}

        /* Metric & status cards */
        .tg-card {{
            background: {PALETTE["bg_card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.75rem;
        }}

        .tg-card-accent {{
            border-left: 4px solid {PALETTE["accent"]};
        }}

        .tg-kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {PALETTE["text_secondary"]};
            margin-bottom: 0.35rem;
        }}

        .tg-kpi-value {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {PALETTE["text_primary"]};
            line-height: 1.15;
        }}

        .tg-kpi-sub {{
            font-size: 0.78rem;
            color: {PALETTE["text_secondary"]};
            margin-top: 0.25rem;
        }}

        /* Outcome badges */
        .tg-badge {{
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }}
        .tg-badge-manipulated {{
            background: rgba(239, 68, 68, 0.15);
            color: #FCA5A5;
            border: 1px solid rgba(239, 68, 68, 0.45);
        }}
        .tg-badge-authentic {{
            background: rgba(16, 185, 129, 0.15);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }}
        .tg-badge-inconclusive {{
            background: rgba(245, 158, 11, 0.15);
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.45);
        }}

        /* Header banner */
        .tg-banner {{
            background: linear-gradient(135deg, #111827 0%, #0F2027 100%);
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["accent"]};
            border-radius: 10px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1.1rem;
        }}
        .tg-banner-title {{
            font-size: 1.4rem;
            font-weight: 700;
            color: {PALETTE["text_primary"]};
            margin: 0;
        }}
        .tg-banner-sub {{
            font-size: 0.88rem;
            color: {PALETTE["text_secondary"]};
            margin-top: 0.25rem;
        }}

        /* Buttons */
        .stButton > button[kind="primary"] {{
            background-color: {PALETTE["accent"]};
            color: #04130E;
            border: none;
            font-weight: 600;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: #059669;
            color: #FFFFFF;
        }}

        /* Code / hash monospace box */
        .tg-hash {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.78rem;
            background: #0B1220;
            border: 1px solid {PALETTE["border"]};
            padding: 0.35rem 0.6rem;
            border-radius: 6px;
            color: #6EE7B7;
            word-break: break-all;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_outcome_badge(outcome: str) -> str:
    """Return HTML span badge for one of the three official fusion outcomes."""
    lower = outcome.lower()
    if "manipulated" in lower:
        cls = "tg-badge-manipulated"
    elif "no strong" in lower or "authentic" in lower:
        cls = "tg-badge-authentic"
    else:
        cls = "tg-badge-inconclusive"
    return f'<span class="tg-badge {cls}">{outcome}</span>'
