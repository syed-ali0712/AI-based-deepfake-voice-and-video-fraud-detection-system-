"""About the Project & Academic Documentation UI page."""

from __future__ import annotations

import streamlit as st

from config import APP_VERSION, AUDIO_MODEL_CATALOG, LEGAL_DISCLAIMER, VIDEO_MODEL_CATALOG
from ui.common import render_banner


def render_about_page() -> None:
    render_banner(
        "About TRUTHGUARD AI",
        f"Academic & Cybersecurity Architecture Overview — Version {APP_VERSION}",
    )

    st.markdown(
        """
        ### Project Objective
        **TRUTHGUARD AI** is a modular, locally runnable deepfake voice and video forensic analysis system
        designed for academic cybersecurity demonstration and investigative triage. Rather than claiming
        binary certainty from black-box scores, the platform separates:
        1. **Detected evidence of manipulation** (`Potentially manipulated`)
        2. **Detected evidence consistent with authentic media** (`No strong manipulation indicators detected`)
        3. **Inconclusive or insufficient evidence** (`Inconclusive`)
        """
    )

    st.markdown("### Integrated Models & Licenses")
    rows = []
    for mid, meta in AUDIO_MODEL_CATALOG.items():
        rows.append(
            {
                "Modality": "Audio",
                "Model ID": mid,
                "Architecture": meta["architecture"],
                "Parameters": meta["params"],
                "License": meta["license"],
            }
        )
    for mid, meta in VIDEO_MODEL_CATALOG.items():
        rows.append(
            {
                "Modality": "Video (Face)",
                "Model ID": mid,
                "Architecture": meta["architecture"],
                "Parameters": meta["params"],
                "License": meta["license"],
            }
        )
    rows.append(
        {
            "Modality": "Landmarks",
            "Model ID": "MediaPipe Face Landmarker",
            "Architecture": "BlazeFace + 468-pt 3D Face Mesh",
            "Parameters": "Lightweight (~MB)",
            "License": "Apache-2.0",
        }
    )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    st.markdown(
        """
        ### Security & Privacy Engineering
        - **Input Validation:** Strict extension allowlist + magic-byte signature verification + size caps (50 MB audio / 200 MB video).
        - **Traceability Without Claiming Authenticity:** SHA-256 digests identify exact byte streams in reports and SQLite logs; hashes do **not** verify whether media was synthetically generated before upload.
        - **Ephemeral Processing:** Uploads run inside isolated temporary files shredded immediately after analysis unless the user explicitly enables retention.
        - **Path Sanitization:** Internal OS paths are stripped from error messages and filenames.

        ### Key Limitations
        - Pretrained deepfake detectors can misclassify heavily compressed social-media audio/video, noisy environments, or newly released generative models (concept drift).
        - The Audio-Video Lip-Sync module is **experimental** (MediaPipe mouth aperture dynamics vs. audio RMS speech envelope), not a validated SyncNet neural model.
        - Frame-level ViT detectors analyze spatial face crops independently and do not verify long-range identity consistency alone.
        """
    )
    st.warning(f"**Investigative Disclaimer:** {LEGAL_DISCLAIMER}")
