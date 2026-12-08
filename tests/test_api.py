"""Tests for the Vercel-compatible FastAPI entrypoint and endpoints (in-memory ASGI)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from app import app


def _request(method: str, path: str, **kwargs: Any) -> httpx.Response:
    async def _run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(_run())


def test_root_serves_html() -> None:
    res = _request("GET", "/")
    assert res.status_code == 200
    assert "TRUTHGUARD AI" in res.text


def test_health_endpoint() -> None:
    res = _request("GET", "/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["app"] == "TRUTHGUARD AI"
    assert "audio_models" in body
    assert "video_models" in body


def test_dashboard_endpoint() -> None:
    res = _request("GET", "/api/dashboard")
    assert res.status_code == 200
    body = res.json()
    assert "stats" in body
    assert "recent" in body


def test_audio_analyze_and_pdf_report_flow(valid_wav_bytes: bytes) -> None:
    res = _request(
        "POST",
        "/api/analyze/audio",
        files={"file": ("api_test.wav", valid_wav_bytes, "audio/wav")},
        data={"run_ai_model": "false"},
    )
    assert res.status_code == 200
    body = res.json()
    aid = body["analysis_id"]
    assert body["audio"]["status"] == "fallback_only"
    assert "waveform_t" in body["charts"]

    pdf_res = _request("GET", f"/api/report/{aid}")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF-")

    del_res = _request("DELETE", f"/api/history/{aid}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True


def test_invalid_upload_returns_400() -> None:
    res = _request(
        "POST",
        "/api/analyze/audio",
        files={"file": ("bad.exe", b"MZ" + b"\x00" * 100, "application/octet-stream")},
    )
    assert res.status_code == 400
