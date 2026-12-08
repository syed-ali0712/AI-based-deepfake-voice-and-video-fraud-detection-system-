"""Forensic PDF report generator using ReportLab."""

from __future__ import annotations

import base64
import io
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import APP_NAME, APP_SUBTITLE, APP_VERSION, LEGAL_DISCLAIMER
from utils.helpers import format_bytes, format_duration


def _styled_table(rows: list[list[Any]], col_widths: list[float] | None = None) -> Table:
    table = Table(rows, colWidths=col_widths, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#10B981")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def generate_pdf_report_bytes(
    *,
    analysis_id: str,
    timestamp_utc: str,
    file_name: str,
    file_type: str,
    file_size_bytes: int,
    sha256: str,
    models_used: list[str],
    final_assessment: str,
    fusion_summary: dict[str, Any] | None = None,
    audio_summary: dict[str, Any] | None = None,
    video_summary: dict[str, Any] | None = None,
    lipsync_summary: dict[str, Any] | None = None,
    audio_chart_png: bytes | None = None,
    video_chart_png: bytes | None = None,
    suspicious_frame_b64_list: list[tuple[float, str]] | None = None,
) -> bytes:
    """Build a complete forensic analysis PDF and return raw PDF bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"{APP_NAME} Forensic Report - {analysis_id}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TGTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=2,
    )
    sub_style = ParagraphStyle(
        "TGSub",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#059669"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "TGH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "TGBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
    )
    warn_style = ParagraphStyle(
        "TGWarn",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        backColor=colors.HexColor("#FEF3C7"),
        borderColor=colors.HexColor("#F59E0B"),
        borderWidth=0.6,
        borderPadding=6,
        textColor=colors.HexColor("#78350F"),
    )

    story: list[Any] = []
    story.append(Paragraph(f"{APP_NAME} — Forensic Media Analysis Report", title_style))
    story.append(Paragraph(f"{APP_SUBTITLE} | v{APP_VERSION}", sub_style))

    # Case & File Metadata
    story.append(Paragraph("1. Case & File Traceability", h2_style))
    meta_rows = [
        ["Field", "Value"],
        ["Analysis ID", analysis_id],
        ["Timestamp (UTC)", timestamp_utc],
        ["File Name", file_name],
        ["Analysis Mode", file_type.upper()],
        ["File Size", format_bytes(file_size_bytes)],
        ["SHA-256 Digest (Traceability Only)", Paragraph(sha256 or "N/A", body_style)],
        ["Models / Engines Used", Paragraph(", ".join(models_used) if models_used else "None", body_style)],
    ]
    if audio_summary and audio_summary.get("duration_sec"):
        meta_rows.append(
            [
                "Audio Stream Metadata",
                f"Duration: {format_duration(audio_summary.get('duration_sec'))} | "
                f"Original SR: {audio_summary.get('sample_rate_original')} Hz | "
                f"Processed SR: {audio_summary.get('sample_rate_processed')} Hz",
            ]
        )
    if video_summary and video_summary.get("metadata"):
        vm = video_summary["metadata"]
        meta_rows.append(
            [
                "Video Stream Metadata",
                f"Duration: {format_duration(vm.get('duration_sec'))} | "
                f"{vm.get('width')}x{vm.get('height')} @ {vm.get('fps', 0):.2f} fps | "
                f"Frames: {vm.get('frame_count')} | Codec: {vm.get('codec')}",
            ]
        )

    story.append(_styled_table(meta_rows, col_widths=[2.0 * inch, 4.9 * inch]))
    story.append(Spacer(1, 8))

    # Final Assessment
    story.append(Paragraph("2. Overall Evidence Assessment", h2_style))
    story.append(Paragraph(f"<b>Assessment Outcome:</b> {final_assessment}", body_style))
    if fusion_summary:
        story.append(Spacer(1, 3))
        story.append(
            Paragraph(
                f"<b>Uncertainty Level:</b> {fusion_summary.get('uncertainty_level', 'N/A')} | "
                f"<b>Cross-Modal Conflict:</b> {'Yes' if fusion_summary.get('conflict_detected') else 'No'}",
                body_style,
            )
        )
        story.append(Spacer(1, 3))
        story.append(Paragraph(fusion_summary.get("explanation", ""), body_style))
        if fusion_summary.get("conflict_summary"):
            story.append(Spacer(1, 3))
            story.append(Paragraph(f"<b>Conflict Detail:</b> {fusion_summary['conflict_summary']}", body_style))

    # Modality Methods & Indicators
    story.append(Paragraph("3. Detection Methods & Observed Indicators", h2_style))
    indicators: list[str] = []
    limitations: list[str] = []

    if audio_summary:
        story.append(
            Paragraph(
                f"<b>Audio Analysis ({audio_summary.get('status', 'unknown')}):</b> "
                f"Model={audio_summary.get('model_name', 'N/A')}, "
                f"Mean Fake Score={audio_summary.get('mean_fake_prob', 'N/A')}, "
                f"Window Std={audio_summary.get('std_fake_prob', 'N/A')}.",
                body_style,
            )
        )
        indicators.extend(audio_summary.get("detected_indicators", []))
        limitations.extend(audio_summary.get("limitations", []))

    if video_summary:
        story.append(Spacer(1, 3))
        story.append(
            Paragraph(
                f"<b>Video Analysis ({video_summary.get('status', 'unknown')}):</b> "
                f"Model={video_summary.get('model_name', 'N/A')}, "
                f"Frames Analysed={video_summary.get('frames_analysed', 0)}, "
                f"Frames With Faces={video_summary.get('frames_with_faces', 0)}, "
                f"Mean Fake Score={video_summary.get('mean_fake_prob', 'N/A')}.",
                body_style,
            )
        )
        indicators.extend(video_summary.get("detected_indicators", []))
        limitations.extend(video_summary.get("limitations", []))

    if lipsync_summary:
        story.append(Spacer(1, 3))
        story.append(
            Paragraph(
                f"<b>Audio-Video Synchronization (EXPERIMENTAL - {lipsync_summary.get('status', 'unknown')}):</b> "
                f"{lipsync_summary.get('sync_status_label', 'N/A')} | "
                f"Zero-lag correlation={lipsync_summary.get('zero_lag_correlation', 'N/A')}.",
                body_style,
            )
        )
        indicators.extend(lipsync_summary.get("indicators", []))
        limitations.extend(lipsync_summary.get("limitations", []))

    if indicators:
        story.append(Spacer(1, 4))
        ind_rows = [["#", "Observed Indicator"]]
        for i, ind in enumerate(dict.fromkeys(indicators), start=1):
            ind_rows.append([str(i), Paragraph(str(ind), body_style)])
        story.append(_styled_table(ind_rows, col_widths=[0.4 * inch, 6.5 * inch]))

    # Visual Evidence
    if audio_chart_png or video_chart_png or suspicious_frame_b64_list:
        story.append(Paragraph("4. Visual Forensic Evidence", h2_style))
        if audio_chart_png:
            story.append(RLImage(io.BytesIO(audio_chart_png), width=6.6 * inch, height=3.8 * inch))
            story.append(Spacer(1, 6))
        if video_chart_png:
            story.append(RLImage(io.BytesIO(video_chart_png), width=6.6 * inch, height=2.4 * inch))
            story.append(Spacer(1, 6))
        if suspicious_frame_b64_list:
            story.append(Paragraph("<b>Suspicious Frame Snapshots:</b>", body_style))
            story.append(Spacer(1, 4))
            snap_cells: list[Any] = []
            for ts_val, b64_str in suspicious_frame_b64_list[:4]:
                raw_img = base64.b64decode(b64_str)
                img_flow = RLImage(io.BytesIO(raw_img), width=2.8 * inch, height=1.7 * inch)
                snap_cells.append([img_flow, Paragraph(f"Timestamp: {ts_val:.2f}s", body_style)])
            # Pair snapshots into 2-column rows
            grid_rows: list[list[Any]] = []
            for idx in range(0, len(snap_cells), 2):
                left = snap_cells[idx]
                right = snap_cells[idx + 1] if idx + 1 < len(snap_cells) else ["", ""]
                grid_rows.append([left[0], right[0]])
                grid_rows.append([left[1], right[1]])
            snap_tbl = Table(grid_rows, colWidths=[3.3 * inch, 3.3 * inch])
            snap_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story.append(snap_tbl)

    # Limitations & Disclaimer
    story.append(Paragraph("5. Limitations & Investigative Notice", h2_style))
    unique_lims = list(dict.fromkeys(limitations))[:8]
    for lim in unique_lims:
        story.append(Paragraph(f"• {lim}", body_style))
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            f"<b>IMPORTANT NOTICE:</b> {LEGAL_DISCLAIMER} "
            "Note: A SHA-256 hash uniquely identifies the analysed byte stream for audit traceability "
            "and does NOT prove that the media is genuine or unedited prior to upload.",
            warn_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
