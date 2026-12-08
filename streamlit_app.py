"""TRUTHGUARD AI — Local Streamlit Application Entry Point."""

from __future__ import annotations

import streamlit as st

from config import APP_NAME, APP_SUBTITLE, APP_VERSION
from database.database import init_db
from database.history_manager import HistoryManager
from ui.pages.about_page import render_about_page
from ui.pages.audio_page import render_audio_page
from ui.pages.audiovideo_page import render_audiovideo_page
from ui.pages.dashboard import render_dashboard_page
from ui.pages.history_page import render_history_page
from ui.pages.reports_page import render_reports_page
from ui.pages.video_page import render_video_page
from ui.styles import inject_custom_css

st.set_page_config(
    page_title=f"{APP_NAME} — Deepfake Forensics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    init_db()
    inject_custom_css()
    history = HistoryManager()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.4rem 0 0.8rem 0; border-bottom: 1px solid #24324A;">
                <div style="font-size: 1.25rem; font-weight: 700; color: #10B981;">🛡️ {APP_NAME}</div>
                <div style="font-size: 0.76rem; color: #94A3B8; margin-top: 0.15rem;">
                    {APP_SUBTITLE}
                </div>
                <div style="font-size: 0.72rem; color: #64748B; margin-top: 0.25rem;">
                    v{APP_VERSION} • Local Forensic Mode
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            [
                "Dashboard",
                "Audio Deepfake Detection",
                "Video Deepfake Detection",
                "Audio-Video Analysis",
                "Analysis History",
                "Reports",
                "About the Project",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.caption(
            "Privacy: Uploaded files are processed in ephemeral temp storage and never retained "
            "permanently unless explicitly enabled."
        )

    if page == "Dashboard":
        render_dashboard_page(history)
    elif page == "Audio Deepfake Detection":
        render_audio_page(history)
    elif page == "Video Deepfake Detection":
        render_video_page(history)
    elif page == "Audio-Video Analysis":
        render_audiovideo_page(history)
    elif page == "Analysis History":
        render_history_page(history)
    elif page == "Reports":
        render_reports_page(history)
    elif page == "About the Project":
        render_about_page()


if __name__ == "__main__":
    main()
