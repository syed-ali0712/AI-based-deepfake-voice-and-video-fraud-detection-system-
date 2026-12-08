"""Video deepfake detection pipeline: frame sampling, face cropping, and ViT analysis."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from config import (
    DEFAULT_MAX_FRAMES,
    DEFAULT_SAMPLE_INTERVAL_SEC,
    DEFAULT_VIDEO_MODEL,
    VIDEO_MODEL_CATALOG,
)
from models.model_manager import ModelManager, get_model_manager
from models.video_model import (
    FaceBox,
    FacePrediction,
    FaceRegionDetector,
    classify_face_crops,
)
from modules.feature_extractor import compute_face_visual_metrics, compute_landmark_metrics
from modules.file_validator import ValidationResult, validate_uploaded_bytes
from utils.helpers import generate_analysis_id, sanitize_error_message, utc_now_iso
from utils.preprocessing import (
    VideoMetadata,
    extract_video_metadata,
    sample_video_frames,
    secure_temp_media_file,
)


@dataclass
class FrameAnalysisEntry:
    """Per-sampled-frame analysis summary and optional thumbnail evidence."""

    frame_index: int
    timestamp_sec: float
    faces_detected: int
    face_detector_backend: str
    max_fake_prob: float | None
    mean_fake_prob: float | None
    entropy: float | None
    is_suspicious: bool
    inter_frame_diff: float | None
    ear: float | None
    mar: float | None
    boundary_sharpness_ratio: float | None
    face_bg_luma_delta: float | None
    annotated_thumbnail_b64: str | None = None
    primary_face_crop_b64: str | None = None


@dataclass
class VideoAnalysisResult:
    """Complete structured output from the Video Deepfake Detection module."""

    analysis_id: str
    timestamp_utc: str
    file_name: str
    file_size_bytes: int
    sha256: str
    status: str  # "completed", "fallback_only", "no_faces", "failed"
    model_id: str
    model_name: str
    model_license: str
    device_used: str
    face_detector_backend: str
    metadata: VideoMetadata | None
    frames_analysed: int
    frames_with_faces: int
    total_face_detections: int
    max_faces_in_frame: int
    mean_fake_prob: float | None
    max_fake_prob: float | None
    std_fake_prob: float | None
    mean_entropy: float | None
    suspicious_timestamps: list[float]
    frame_results: list[FrameAnalysisEntry]
    detected_indicators: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    error_message: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize video analysis metadata and per-frame timeline (excluding large raw arrays)."""
        meta = self.metadata
        return {
            "analysis_id": self.analysis_id,
            "timestamp_utc": self.timestamp_utc,
            "file_name": self.file_name,
            "file_size_bytes": self.file_size_bytes,
            "sha256": self.sha256,
            "status": self.status,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "model_license": self.model_license,
            "device_used": self.device_used,
            "face_detector_backend": self.face_detector_backend,
            "metadata": (
                {
                    "duration_sec": meta.duration_sec,
                    "fps": meta.fps,
                    "frame_count": meta.frame_count,
                    "width": meta.width,
                    "height": meta.height,
                    "has_audio_stream": meta.has_audio_stream,
                    "codec": meta.codec,
                }
                if meta
                else {}
            ),
            "frames_analysed": self.frames_analysed,
            "frames_with_faces": self.frames_with_faces,
            "total_face_detections": self.total_face_detections,
            "max_faces_in_frame": self.max_faces_in_frame,
            "mean_fake_prob": self.mean_fake_prob,
            "max_fake_prob": self.max_fake_prob,
            "std_fake_prob": self.std_fake_prob,
            "mean_entropy": self.mean_entropy,
            "suspicious_timestamps": self.suspicious_timestamps,
            "frame_results": [
                {
                    "frame_index": f.frame_index,
                    "timestamp_sec": f.timestamp_sec,
                    "faces_detected": f.faces_detected,
                    "max_fake_prob": f.max_fake_prob,
                    "mean_fake_prob": f.mean_fake_prob,
                    "entropy": f.entropy,
                    "is_suspicious": f.is_suspicious,
                    "inter_frame_diff": f.inter_frame_diff,
                    "ear": f.ear,
                    "mar": f.mar,
                    "boundary_sharpness_ratio": f.boundary_sharpness_ratio,
                    "face_bg_luma_delta": f.face_bg_luma_delta,
                    "annotated_thumbnail_b64": f.annotated_thumbnail_b64 if f.is_suspicious else None,
                }
                for f in self.frame_results
            ],
            "detected_indicators": self.detected_indicators,
            "limitations": self.limitations,
            "error_message": self.error_message,
        }


def _encode_rgb_b64(rgb: np.ndarray, max_width: int = 360) -> str:
    """Encode an RGB image as compact base64 JPEG for UI inspection & PDF snapshots."""
    h, w = rgb.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        rgb = cv2.resize(rgb, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _annotate_frame(
    rgb: np.ndarray,
    boxes: list[FaceBox],
    preds: list[FacePrediction],
) -> np.ndarray:
    """Draw face bounding boxes and per-face model labels onto a copy of the frame."""
    canvas = rgb.copy()
    pred_by_idx = {p.face_index: p for p in preds}
    for idx, box in enumerate(boxes):
        pred = pred_by_idx.get(idx)
        if pred is not None:
            is_fake = pred.fake_probability >= 0.55
            color = (239, 68, 68) if is_fake else (16, 185, 129)
            label = f"{pred.predicted_label} ({pred.fake_probability:.0%})"
        else:
            color = (245, 158, 11)
            label = "Face detected"

        cv2.rectangle(canvas, (box.x1, box.y1), (box.x2, box.y2), color, 2)
        cv2.putText(
            canvas,
            label,
            (box.x1, max(16, box.y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def analyze_video_bytes(
    filename: str,
    data: bytes,
    model_id: str = DEFAULT_VIDEO_MODEL,
    sample_interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC,
    max_frames: int = DEFAULT_MAX_FRAMES,
    force_cpu: bool = False,
    run_ai_model: bool = True,
    model_manager: ModelManager | None = None,
    analysis_id: str | None = None,
) -> VideoAnalysisResult:
    """Validate, sample frames, detect faces, and run ViT deepfake analysis."""
    aid = analysis_id or generate_analysis_id()
    ts = utc_now_iso()
    validation: ValidationResult = validate_uploaded_bytes(
        filename=filename, data=data, expected_kind="video"
    )
    if not validation.is_valid:
        return VideoAnalysisResult(
            analysis_id=aid,
            timestamp_utc=ts,
            file_name=validation.sanitized_name,
            file_size_bytes=validation.size_bytes,
            sha256=validation.sha256 or "",
            status="failed",
            model_id=model_id,
            model_name=model_id,
            model_license="Unknown",
            device_used="none",
            face_detector_backend="none",
            metadata=None,
            frames_analysed=0,
            frames_with_faces=0,
            total_face_detections=0,
            max_faces_in_frame=0,
            mean_fake_prob=None,
            max_fake_prob=None,
            std_fake_prob=None,
            mean_entropy=None,
            suspicious_timestamps=[],
            frame_results=[],
            error_message=validation.error_message,
        )

    with secure_temp_media_file(data, validation.extension) as temp_path:
        return analyze_video_file_path(
            file_path=temp_path,
            display_name=validation.sanitized_name,
            file_size_bytes=validation.size_bytes,
            sha256=validation.sha256 or "",
            model_id=model_id,
            sample_interval_sec=sample_interval_sec,
            max_frames=max_frames,
            force_cpu=force_cpu,
            run_ai_model=run_ai_model,
            model_manager=model_manager,
            analysis_id=aid,
            timestamp_utc=ts,
            extra_warnings=validation.warnings,
        )


def analyze_video_file_path(
    *,
    file_path: Path,
    display_name: str,
    file_size_bytes: int,
    sha256: str,
    model_id: str = DEFAULT_VIDEO_MODEL,
    sample_interval_sec: float = DEFAULT_SAMPLE_INTERVAL_SEC,
    max_frames: int = DEFAULT_MAX_FRAMES,
    force_cpu: bool = False,
    run_ai_model: bool = True,
    model_manager: ModelManager | None = None,
    analysis_id: str | None = None,
    timestamp_utc: str | None = None,
    extra_warnings: list[str] | None = None,
) -> VideoAnalysisResult:
    """Execute the video analysis pipeline on a temporary video file path."""
    aid = analysis_id or generate_analysis_id()
    ts = timestamp_utc or utc_now_iso()
    mgr = model_manager or get_model_manager()
    meta_cfg = VIDEO_MODEL_CATALOG.get(model_id, {})
    model_name = meta_cfg.get("display_name", model_id)
    model_license = meta_cfg.get("license", "Unknown")

    try:
        vmeta = extract_video_metadata(file_path)
        sampled_frames = sample_video_frames(
            file_path,
            vmeta,
            interval_sec=sample_interval_sec,
            max_frames=max_frames,
        )
    except Exception as exc:
        return VideoAnalysisResult(
            analysis_id=aid,
            timestamp_utc=ts,
            file_name=display_name,
            file_size_bytes=file_size_bytes,
            sha256=sha256,
            status="failed",
            model_id=model_id,
            model_name=model_name,
            model_license=model_license,
            device_used="none",
            face_detector_backend="none",
            metadata=None,
            frames_analysed=0,
            frames_with_faces=0,
            total_face_detections=0,
            max_faces_in_frame=0,
            mean_fake_prob=None,
            max_fake_prob=None,
            std_fake_prob=None,
            mean_entropy=None,
            suspicious_timestamps=[],
            frame_results=[],
            error_message=sanitize_error_message(exc),
        )

    face_detector = FaceRegionDetector(mgr)
    bundle = None
    device_used = "cpu"
    limitations: list[str] = list(extra_warnings or [])
    if meta_cfg.get("notes"):
        limitations.append(meta_cfg["notes"])

    if run_ai_model:
        bundle, load_err = mgr.load_video_model(model_id, force_cpu=force_cpu)
        if bundle is not None:
            device_used = bundle.device
        else:
            limitations.append(
                f"Video deepfake model could not be loaded ({load_err}). "
                "Running face-region & temporal descriptor fallback only."
            )
    else:
        limitations.append("AI model inference was disabled; visual descriptor analysis only.")

    frame_entries: list[FrameAnalysisEntry] = []
    prev_gray: np.ndarray | None = None
    all_fake_probs: list[float] = []
    all_entropies: list[float] = []
    suspicious_timestamps: list[float] = []
    frames_with_faces = 0
    total_face_detections = 0
    max_faces_in_frame = 0
    ear_series: list[float] = []

    for sf in sampled_frames:
        gray = cv2.cvtColor(sf.rgb_image, cv2.COLOR_RGB2GRAY)
        inter_diff: float | None = None
        if prev_gray is not None and prev_gray.shape == gray.shape:
            inter_diff = round(float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)))), 3)
        prev_gray = gray

        boxes, landmarks_list = face_detector.detect_faces_and_landmarks(sf.rgb_image)
        n_faces = len(boxes)
        total_face_detections += n_faces
        max_faces_in_frame = max(max_faces_in_frame, n_faces)
        if n_faces > 0:
            frames_with_faces += 1

        preds: list[FacePrediction] = []
        if n_faces > 0 and bundle is not None:
            preds = classify_face_crops(bundle, sf.rgb_image, boxes)

        lm_metrics = (
            compute_landmark_metrics(
                landmarks_list[0], sf.rgb_image.shape[1], sf.rgb_image.shape[0]
            )
            if landmarks_list
            else {}
        )
        vis_metrics = (
            compute_face_visual_metrics(
                sf.rgb_image, boxes[0].x1, boxes[0].y1, boxes[0].x2, boxes[0].y2
            )
            if boxes
            else {}
        )

        if "ear" in lm_metrics:
            ear_series.append(lm_metrics["ear"])

        frame_max_fake: float | None = None
        frame_mean_fake: float | None = None
        frame_entropy: float | None = None
        is_suspicious = False
        crop_b64: str | None = None

        if preds:
            probs = [p.fake_probability for p in preds]
            ents = [p.entropy for p in preds]
            frame_max_fake = round(float(max(probs)), 4)
            frame_mean_fake = round(float(np.mean(probs)), 4)
            frame_entropy = round(float(np.mean(ents)), 4)
            all_fake_probs.append(frame_max_fake)
            all_entropies.append(frame_entropy)
            is_suspicious = frame_max_fake >= 0.60
            if is_suspicious:
                suspicious_timestamps.append(sf.timestamp_sec)
            worst_pred = max(preds, key=lambda p: p.fake_probability)
            crop_b64 = _encode_rgb_b64(worst_pred.crop_rgb, max_width=224)

        annotated = _annotate_frame(sf.rgb_image, boxes, preds)
        thumb_b64 = _encode_rgb_b64(annotated, max_width=360)

        frame_entries.append(
            FrameAnalysisEntry(
                frame_index=sf.frame_index,
                timestamp_sec=sf.timestamp_sec,
                faces_detected=n_faces,
                face_detector_backend=face_detector.backend_name,
                max_fake_prob=frame_max_fake,
                mean_fake_prob=frame_mean_fake,
                entropy=frame_entropy,
                is_suspicious=is_suspicious,
                inter_frame_diff=inter_diff,
                ear=lm_metrics.get("ear"),
                mar=lm_metrics.get("mar"),
                boundary_sharpness_ratio=vis_metrics.get("boundary_sharpness_ratio"),
                face_bg_luma_delta=vis_metrics.get("face_bg_luma_delta"),
                annotated_thumbnail_b64=thumb_b64,
                primary_face_crop_b64=crop_b64,
            )
        )

    indicators: list[str] = []
    if frames_with_faces == 0:
        status = "no_faces"
        indicators.append(
            "No human faces were detected in the sampled frames; facial deepfake classification could not run."
        )
        limitations.append(
            "Basic frame difference and face detection are not deepfake classifiers; without detected faces, video deepfake status is inconclusive."
        )
    elif bundle is None or not all_fake_probs:
        status = "fallback_only"
        indicators.append(
            f"Detected faces in {frames_with_faces}/{len(sampled_frames)} sampled frames, but AI face classifier was unavailable."
        )
    else:
        status = "completed"

    mean_fake = round(float(np.mean(all_fake_probs)), 4) if all_fake_probs else None
    max_fake = round(float(np.max(all_fake_probs)), 4) if all_fake_probs else None
    std_fake = round(float(np.std(all_fake_probs)), 4) if all_fake_probs else None
    mean_ent = round(float(np.mean(all_entropies)), 4) if all_entropies else None

    if mean_fake is not None:
        if mean_fake >= 0.65:
            indicators.append(
                f"ViT face classifier ({model_name}) produced elevated mean deepfake probability ({mean_fake:.1%}) across {frames_with_faces} face-bearing frames."
            )
        elif mean_fake <= 0.35:
            indicators.append(
                f"ViT face classifier ({model_name}) produced low mean deepfake probability ({mean_fake:.1%}) across {frames_with_faces} face-bearing frames."
            )
        else:
            indicators.append(
                f"ViT face classifier ({model_name}) yielded borderline mean score ({mean_fake:.1%}); manual frame inspection recommended."
            )

    if max_faces_in_frame > 1:
        indicators.append(
            f"Multiple faces detected (up to {max_faces_in_frame} faces in a single frame); per-frame scores reflect the highest-risk detected face."
        )
    if suspicious_timestamps:
        indicators.append(
            f"Flagged {len(suspicious_timestamps)} sampled frame(s) with deepfake score >= 60%."
        )
    if len(ear_series) >= 6:
        ear_std = float(np.std(ear_series))
        if ear_std < 0.012:
            indicators.append(
                f"Low eye-aspect-ratio variation (EAR std = {ear_std:.4f}) across sampled frames (can also occur in short clips or steady gaze)."
            )

    if vmeta.duration_sec < 1.5:
        limitations.append("Very short video duration limits temporal consistency assessment.")

    limitations.append(
        "Frame-level ViT classifiers evaluate spatial face crops independently and do not verify temporal identity continuity or compressed-stream artifacts alone."
    )

    return VideoAnalysisResult(
        analysis_id=aid,
        timestamp_utc=ts,
        file_name=display_name,
        file_size_bytes=file_size_bytes,
        sha256=sha256,
        status=status,
        model_id=model_id,
        model_name=model_name,
        model_license=model_license,
        device_used=device_used,
        face_detector_backend=face_detector.backend_name,
        metadata=vmeta,
        frames_analysed=len(sampled_frames),
        frames_with_faces=frames_with_faces,
        total_face_detections=total_face_detections,
        max_faces_in_frame=max_faces_in_frame,
        mean_fake_prob=mean_fake,
        max_fake_prob=max_fake,
        std_fake_prob=std_fake,
        mean_entropy=mean_ent,
        suspicious_timestamps=suspicious_timestamps,
        frame_results=frame_entries,
        detected_indicators=indicators,
        limitations=limitations,
    )
