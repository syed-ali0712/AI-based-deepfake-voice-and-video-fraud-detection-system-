"""Tests for ReportLab PDF generation including embedded visual evidence."""

from __future__ import annotations

import base64
import io

from PIL import Image

from config import OUTCOME_INCONCLUSIVE
from modules.audio_detector import analyze_audio_bytes
from modules.report_generator import generate_pdf_report_bytes
from utils.plotting import render_audio_report_png


def test_pdf_report_generation_with_audio_chart(valid_wav_bytes: bytes) -> None:
    audio_res = analyze_audio_bytes(
        filename="report_test.wav",
        data=valid_wav_bytes,
        run_ai_model=False,
    )
    chart_png = render_audio_report_png(audio_res)
    assert chart_png is not None and chart_png.startswith(b"\x89PNG")

    # Also test embedding a synthetic snapshot image
    img = Image.new("RGB", (160, 120), color=(16, 185, 129))
    img_buf = io.BytesIO()
    img.save(img_buf, format="JPEG")
    b64_snap = base64.b64encode(img_buf.getvalue()).decode("ascii")

    pdf_bytes = generate_pdf_report_bytes(
        analysis_id=audio_res.analysis_id,
        timestamp_utc=audio_res.timestamp_utc,
        file_name=audio_res.file_name,
        file_type="audio",
        file_size_bytes=audio_res.file_size_bytes,
        sha256=audio_res.sha256,
        models_used=["AcousticFallbackOnly"],
        final_assessment=OUTCOME_INCONCLUSIVE,
        fusion_summary={
            "outcome": OUTCOME_INCONCLUSIVE,
            "uncertainty_level": "High",
            "conflict_detected": False,
            "explanation": "AI model disabled in unit test.",
        },
        audio_summary=audio_res.to_summary_dict(),
        audio_chart_png=chart_png,
        suspicious_frame_b64_list=[(0.5, b64_snap)],
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5000
