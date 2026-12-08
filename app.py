"""TRUTHGUARD AI — FastAPI Web & Serverless Entry Point (Vercel-compatible)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from config import (
    APP_NAME,
    APP_SUBTITLE,
    APP_VERSION,
    AUDIO_MODEL_CATALOG,
    BASE_DIR,
    DEFAULT_AUDIO_MODEL,
    DEFAULT_MAX_FRAMES,
    DEFAULT_SAMPLE_INTERVAL_SEC,
    DEFAULT_VIDEO_MODEL,
    IS_VERCEL,
    LEGAL_DISCLAIMER,
    MAX_AUDIO_SIZE_BYTES,
    MAX_VIDEO_SIZE_BYTES,
    VIDEO_MODEL_CATALOG,
)
from database.database import init_db
from database.history_manager import HistoryManager
from models.model_manager import get_model_manager
from modules.audio_detector import AudioAnalysisResult, analyze_audio_bytes, analyze_audio_file_path
from modules.file_validator import validate_uploaded_bytes
from modules.fusion_engine import fuse_multimodal_evidence
from modules.lipsync_detector import analyze_lipsync_from_path
from modules.report_generator import generate_pdf_report_bytes
from modules.video_detector import analyze_video_bytes, analyze_video_file_path
from utils.helpers import generate_analysis_id, utc_now_iso
from utils.plotting import render_audio_report_png, render_video_timeline_png
from utils.preprocessing import secure_temp_media_file

PUBLIC_DIR = BASE_DIR / "public"

init_db()
history = HistoryManager()

app = FastAPI(
    title=APP_NAME,
    description=APP_SUBTITLE,
    version=APP_VERSION,
)

if PUBLIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(PUBLIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def serve_index() -> Any:
    index_path = PUBLIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse(
            f"<h1>{APP_NAME}</h1><p>API online. Static frontend not found.</p>"
        )
    return FileResponse(str(index_path))


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    hw = get_model_manager().get_hardware_profile()
    return {
        "app": APP_NAME,
        "version": APP_VERSION,
        "is_vercel": IS_VERCEL,
        "device": hw.device,
        "torch_version": hw.torch_version,
        "notes": hw.notes,
        "hf_token_configured": bool(os.environ.get("HF_TOKEN")),
        "max_audio_mb": round(MAX_AUDIO_SIZE_BYTES / (1024 * 1024), 2),
        "max_video_mb": round(MAX_VIDEO_SIZE_BYTES / (1024 * 1024), 2),
        "audio_models": AUDIO_MODEL_CATALOG,
        "video_models": VIDEO_MODEL_CATALOG,
        "disclaimer": LEGAL_DISCLAIMER,
    }


@app.get("/api/dashboard")
def api_dashboard() -> dict[str, Any]:
    stats = history.get_dashboard_stats()
    recent = history.list_analyses(limit=10)
    return {
        "stats": stats,
        "recent": [
            {
                "analysis_id": r.analysis_id,
                "file_name": r.file_name,
                "file_type": r.file_type,
                "file_size_bytes": r.file_size_bytes,
                "timestamp_utc": r.timestamp_utc,
                "result_category": r.result_category,
                "summary": r.summary,
                "models_used": r.models_used,
            }
            for r in recent
        ],
    }


def _audio_chart_payload(res: AudioAnalysisResult) -> dict[str, Any]:
    feat = res.features
    if feat is None:
        return {}
    return {
        "waveform_t": feat.waveform_preview_t,
        "waveform_amp": feat.waveform_preview_amp,
        "speech_intervals": feat.speech_intervals,
        "mel_db": feat.mel_spec_db,
        "mel_times": feat.mel_times_sec,
        "mel_freqs": feat.mel_freqs_hz,
        "frame_times": feat.frame_times_sec,
        "spectral_centroid": feat.spectral_centroid_series,
        "spectral_flatness": feat.spectral_flatness_series,
        "rms": feat.rms_series,
        "zcr": feat.zcr_series,
    }


@app.post("/api/analyze/audio")
async def api_analyze_audio(
    file: UploadFile = File(...),
    model_id: str = Form(DEFAULT_AUDIO_MODEL),
    run_ai_model: bool = Form(True),
    retain_media: bool = Form(False),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    res = analyze_audio_bytes(
        filename=file.filename or "upload.wav",
        data=raw_bytes,
        model_id=model_id,
        run_ai_model=run_ai_model,
    )
    if res.status == "failed":
        raise HTTPException(status_code=400, detail=res.error_message or "Audio analysis failed.")

    decision = fuse_multimodal_evidence(audio_result=res)
    summary_dict = res.to_summary_dict()
    fusion_dict = decision.to_dict()

    history.save_analysis(
        analysis_id=res.analysis_id,
        file_name=res.file_name,
        file_type="audio",
        file_size_bytes=res.file_size_bytes,
        sha256=res.sha256,
        timestamp_utc=res.timestamp_utc,
        models_used=[res.model_id if res.status == "completed" else "AcousticFallbackOnly"],
        result_category=decision.outcome,
        summary=decision.explanation,
        result_payload={"mode": "audio", "audio": summary_dict, "fusion": fusion_dict},
        retain_media_bytes=raw_bytes if (retain_media and not IS_VERCEL) else None,
    )

    return {
        "analysis_id": res.analysis_id,
        "audio": summary_dict,
        "charts": _audio_chart_payload(res),
        "fusion": fusion_dict,
    }


@app.post("/api/analyze/video")
async def api_analyze_video(
    file: UploadFile = File(...),
    model_id: str = Form(DEFAULT_VIDEO_MODEL),
    sample_interval_sec: float = Form(DEFAULT_SAMPLE_INTERVAL_SEC),
    max_frames: int = Form(DEFAULT_MAX_FRAMES),
    run_ai_model: bool = Form(True),
    retain_media: bool = Form(False),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    res = analyze_video_bytes(
        filename=file.filename or "upload.mp4",
        data=raw_bytes,
        model_id=model_id,
        sample_interval_sec=sample_interval_sec,
        max_frames=max_frames,
        run_ai_model=run_ai_model,
    )
    if res.status == "failed":
        raise HTTPException(status_code=400, detail=res.error_message or "Video analysis failed.")

    decision = fuse_multimodal_evidence(video_result=res)
    summary_dict = res.to_summary_dict()
    fusion_dict = decision.to_dict()

    history.save_analysis(
        analysis_id=res.analysis_id,
        file_name=res.file_name,
        file_type="video",
        file_size_bytes=res.file_size_bytes,
        sha256=res.sha256,
        timestamp_utc=res.timestamp_utc,
        models_used=[res.model_id if res.status == "completed" else res.face_detector_backend],
        result_category=decision.outcome,
        summary=decision.explanation,
        result_payload={"mode": "video", "video": summary_dict, "fusion": fusion_dict},
        retain_media_bytes=raw_bytes if (retain_media and not IS_VERCEL) else None,
    )

    return {
        "analysis_id": res.analysis_id,
        "video": summary_dict,
        "fusion": fusion_dict,
    }


@app.post("/api/analyze/audiovideo")
async def api_analyze_audiovideo(
    file: UploadFile = File(...),
    audio_model_id: str = Form(DEFAULT_AUDIO_MODEL),
    video_model_id: str = Form(DEFAULT_VIDEO_MODEL),
    sample_interval_sec: float = Form(DEFAULT_SAMPLE_INTERVAL_SEC),
    max_frames: int = Form(DEFAULT_MAX_FRAMES),
    run_ai_model: bool = Form(True),
    retain_media: bool = Form(False),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    validation = validate_uploaded_bytes(
        file.filename or "upload.mp4", raw_bytes, expected_kind="video"
    )
    if not validation.is_valid:
        raise HTTPException(status_code=400, detail=validation.error_message or "Invalid video file.")

    aid = generate_analysis_id()
    ts = utc_now_iso()

    with secure_temp_media_file(raw_bytes, validation.extension) as temp_path:
        vid_res = analyze_video_file_path(
            file_path=temp_path,
            display_name=validation.sanitized_name,
            file_size_bytes=validation.size_bytes,
            sha256=validation.sha256 or "",
            model_id=video_model_id,
            sample_interval_sec=sample_interval_sec,
            max_frames=max_frames,
            run_ai_model=run_ai_model,
            analysis_id=aid,
            timestamp_utc=ts,
            extra_warnings=validation.warnings,
        )
        if vid_res.status == "failed":
            raise HTTPException(status_code=400, detail=vid_res.error_message or "Video processing failed.")

        audio_res: AudioAnalysisResult | None = None
        if vid_res.metadata and vid_res.metadata.has_audio_stream:
            audio_res = analyze_audio_file_path(
                file_path=temp_path,
                display_name=validation.sanitized_name,
                file_size_bytes=validation.size_bytes,
                sha256=validation.sha256 or "",
                model_id=audio_model_id,
                run_ai_model=run_ai_model,
                analysis_id=aid,
                timestamp_utc=ts,
            )
            if audio_res.status == "failed":
                audio_res = None

        lipsync_res = analyze_lipsync_from_path(temp_path)

    decision = fuse_multimodal_evidence(
        audio_result=audio_res,
        video_result=vid_res,
        lipsync_result=lipsync_res,
    )

    models_used = []
    if audio_res and audio_res.status == "completed":
        models_used.append(audio_res.model_id)
    if vid_res.status == "completed":
        models_used.append(vid_res.model_id)
    if lipsync_res.status == "completed":
        models_used.append("Experimental-MAR-RMS-Sync")
    if not models_used:
        models_used = [vid_res.face_detector_backend]

    audio_sum = audio_res.to_summary_dict() if audio_res else None
    video_sum = vid_res.to_summary_dict()
    lipsync_sum = lipsync_res.to_summary_dict()
    lipsync_sum["timeline_timestamps_sec"] = lipsync_res.timeline_timestamps_sec
    lipsync_sum["audio_envelope_norm"] = lipsync_res.audio_envelope_norm
    lipsync_sum["mouth_activity_norm"] = lipsync_res.mouth_activity_norm
    fusion_dict = decision.to_dict()

    history.save_analysis(
        analysis_id=aid,
        file_name=validation.sanitized_name,
        file_type="audiovideo",
        file_size_bytes=validation.size_bytes,
        sha256=validation.sha256 or "",
        timestamp_utc=ts,
        models_used=models_used,
        result_category=decision.outcome,
        summary=decision.explanation,
        result_payload={
            "mode": "audiovideo",
            "audio": audio_sum,
            "video": video_sum,
            "lipsync": lipsync_sum,
            "fusion": fusion_dict,
        },
        retain_media_bytes=raw_bytes if (retain_media and not IS_VERCEL) else None,
    )

    return {
        "analysis_id": aid,
        "audio": audio_sum,
        "audio_charts": _audio_chart_payload(audio_res) if audio_res else {},
        "video": video_sum,
        "lipsync": lipsync_sum,
        "fusion": fusion_dict,
    }


@app.get("/api/history")
def api_list_history(
    file_type: str | None = Query(None),
    result_category: str | None = Query(None),
    limit: int = Query(100, ge=1, le=200),
) -> dict[str, Any]:
    records = history.list_analyses(
        file_type=file_type,
        result_category=result_category,
        limit=limit,
    )
    return {
        "records": [
            {
                "analysis_id": r.analysis_id,
                "file_name": r.file_name,
                "file_type": r.file_type,
                "file_size_bytes": r.file_size_bytes,
                "sha256": r.sha256,
                "timestamp_utc": r.timestamp_utc,
                "models_used": r.models_used,
                "result_category": r.result_category,
                "summary": r.summary,
            }
            for r in records
        ]
    }


@app.delete("/api/history/{analysis_id}")
def api_delete_history(analysis_id: str) -> dict[str, bool]:
    deleted = history.delete_analysis(analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Analysis ID not found.")
    return {"deleted": True}


@app.get("/api/report/{analysis_id}")
def api_download_report(analysis_id: str) -> Response:
    rec = history.get_analysis(analysis_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Analysis ID not found.")

    payload = rec.result_payload or {}
    video_sum = payload.get("video")
    susp_snaps: list[tuple[float, str]] = []
    if isinstance(video_sum, dict):
        for fr in video_sum.get("frame_results", []):
            if fr.get("is_suspicious") and fr.get("annotated_thumbnail_b64"):
                susp_snaps.append((float(fr["timestamp_sec"]), fr["annotated_thumbnail_b64"]))

    pdf_bytes = generate_pdf_report_bytes(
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
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="TRUTHGUARD_{rec.analysis_id}.pdf"'
        },
    )
