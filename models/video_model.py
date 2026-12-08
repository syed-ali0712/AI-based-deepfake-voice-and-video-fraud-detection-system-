"""Face detection and ViT facial deepfake classification wrapper."""

from __future__ import annotations

import io
import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from config import FACE_CROP_MARGIN, FACE_CROP_SIZE
from models.model_manager import LoadedModelBundle, ModelManager


@dataclass
class FaceBox:
    """Detected face bounding box in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    detector_backend: str


@dataclass
class FacePrediction:
    """Model inference result on a single cropped face."""

    face_index: int
    box: FaceBox
    fake_probability: float
    real_probability: float
    predicted_label: str
    entropy: float
    crop_rgb: np.ndarray


class FaceRegionDetector:
    """Detects faces using MediaPipe FaceLandmarker with OpenCV Haar cascade fallback."""

    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager
        self._landmarker: Any = None
        self._landmarker_checked = False
        self._landmarker_error: str | None = None
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(cascade_path)

    @property
    def backend_name(self) -> str:
        self._ensure_landmarker()
        return "mediapipe_face_landmarker" if self._landmarker is not None else "opencv_haar_fallback"

    def _ensure_landmarker(self) -> None:
        if self._landmarker_checked:
            return
        self._landmarker_checked = True
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as exc:
            self._landmarker = None
            self._landmarker_error = str(exc)
            return

        asset_path, err = self.model_manager.ensure_face_landmarker_asset()
        if asset_path is None:
            self._landmarker_error = err
            return
        try:
            base_options = mp_python.BaseOptions(model_asset_path=str(asset_path))
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                num_faces=4,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            self._mp = mp
        except Exception as exc:
            self._landmarker = None
            self._landmarker_error = str(exc)

    def detect_faces_and_landmarks(
        self, rgb_image: np.ndarray
    ) -> tuple[list[FaceBox], list[Any]]:
        """Detect face bounding boxes and optional MediaPipe 3D landmarks."""
        h, w = rgb_image.shape[:2]
        self._ensure_landmarker()

        if self._landmarker is not None:
            try:
                mp_image = self._mp.Image(
                    image_format=self._mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb_image),
                )
                result = self._landmarker.detect(mp_image)
                boxes: list[FaceBox] = []
                landmarks_list = result.face_landmarks or []
                for lm_set in landmarks_list:
                    xs = [pt.x * w for pt in lm_set]
                    ys = [pt.y * h for pt in lm_set]
                    x1 = max(0, int(min(xs)))
                    y1 = max(0, int(min(ys)))
                    x2 = min(w, int(max(xs)))
                    y2 = min(h, int(max(ys)))
                    if (x2 - x1) >= 20 and (y2 - y1) >= 20:
                        boxes.append(
                            FaceBox(
                                x1=x1,
                                y1=y1,
                                x2=x2,
                                y2=y2,
                                confidence=0.90,
                                detector_backend="mediapipe_face_landmarker",
                            )
                        )
                if boxes:
                    return boxes, landmarks_list
            except Exception:
                pass

        # Fallback to OpenCV Haar Cascade
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        rects = self._haar.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36)
        )
        haar_boxes: list[FaceBox] = []
        for (x, y, bw, bh) in rects:
            haar_boxes.append(
                FaceBox(
                    x1=int(x),
                    y1=int(y),
                    x2=int(min(w, x + bw)),
                    y2=int(min(h, y + bh)),
                    confidence=0.70,
                    detector_backend="opencv_haar_fallback",
                )
            )
        return haar_boxes, []


def crop_face_region(
    rgb_image: np.ndarray,
    box: FaceBox,
    margin: float = FACE_CROP_MARGIN,
    target_size: int = FACE_CROP_SIZE,
) -> np.ndarray:
    """Crop a square padded face ROI and resize cleanly to target_size x target_size."""
    h, w = rgb_image.shape[:2]
    bw = box.x2 - box.x1
    bh = box.y2 - box.y1
    cx = (box.x1 + box.x2) / 2.0
    cy = (box.y1 + box.y2) / 2.0
    side = max(bw, bh) * (1.0 + 2.0 * margin)

    x1 = max(0, int(round(cx - side / 2.0)))
    y1 = max(0, int(round(cy - side / 2.0)))
    x2 = min(w, int(round(cx + side / 2.0)))
    y2 = min(h, int(round(cy + side / 2.0)))

    crop = rgb_image[y1:y2, x1:x2]
    if crop.size == 0:
        crop = rgb_image
    resized = cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return resized


def _resolve_fake_real_indices(id2label: dict[int, str]) -> tuple[int, int]:
    """Map model output label strings to fake vs real indices."""
    fake_idx = None
    real_idx = None
    for idx, name in id2label.items():
        lower = name.lower()
        if any(tok in lower for tok in ("deepfake", "fake", "ai", "synthetic", "manipulated")):
            fake_idx = idx
        elif any(tok in lower for tok in ("realism", "real", "authentic", "genuine", "human")):
            real_idx = idx

    if fake_idx is not None and real_idx is not None:
        return fake_idx, real_idx
    if len(id2label) == 2:
        if fake_idx is not None:
            return fake_idx, 1 - fake_idx
        if real_idx is not None:
            return 1 - real_idx, real_idx
    return 1, 0


def _binary_entropy(p: float) -> float:
    p_clip = float(np.clip(p, 1e-7, 1.0 - 1e-7))
    q_clip = 1.0 - p_clip
    return float(np.clip(-(p_clip * np.log2(p_clip) + q_clip * np.log2(q_clip)), 0.0, 1.0))


def _infer_face_via_hf_api(model_id: str, crop_rgb: np.ndarray) -> tuple[float, float]:
    """Call Hugging Face Router Inference API for 224x224 face classification."""
    token = os.environ.get("HF_TOKEN", "")
    url = f"https://router.huggingface.co/hf-inference/models/{model_id}"
    buf = io.BytesIO()
    Image.fromarray(crop_rgb).save(buf, format="JPEG", quality=90)
    req = urllib.request.Request(
        url,
        data=buf.getvalue(),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "image/jpeg",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    if isinstance(items, dict) and "error" in items:
        raise RuntimeError(items["error"])

    fake_p, real_p = 0.5, 0.5
    for item in items:
        lbl = str(item.get("label", "")).lower()
        sc = float(item.get("score", 0.0))
        if any(tok in lbl for tok in ("deepfake", "fake", "ai", "synthetic", "manipulated")):
            fake_p = sc
        elif any(tok in lbl for tok in ("realism", "real", "authentic", "genuine", "human")):
            real_p = sc
    denom = fake_p + real_p
    if denom > 0:
        fake_p /= denom
        real_p /= denom
    return fake_p, real_p


def classify_face_crops(
    bundle: LoadedModelBundle,
    rgb_image: np.ndarray,
    boxes: list[FaceBox],
) -> list[FacePrediction]:
    """Run ViT deepfake classification across all detected faces in one frame."""
    if not boxes:
        return []

    crops = [crop_face_region(rgb_image, b) for b in boxes]
    predictions: list[FacePrediction] = []

    if bundle.device == "hf_inference_api":
        for idx, (box, crop) in enumerate(zip(boxes, crops)):
            fake_p, real_p = _infer_face_via_hf_api(bundle.model_id, crop)
            predictions.append(
                FacePrediction(
                    face_index=idx,
                    box=box,
                    fake_probability=round(fake_p, 4),
                    real_probability=round(real_p, 4),
                    predicted_label="Deepfake" if fake_p >= 0.5 else "Realism",
                    entropy=round(_binary_entropy(fake_p), 4),
                    crop_rgb=crop,
                )
            )
        return predictions

    import torch

    pil_images = [Image.fromarray(c) for c in crops]
    fake_idx, real_idx = _resolve_fake_real_indices(bundle.id2label)

    with torch.inference_mode():
        inputs = bundle.processor(images=pil_images, return_tensors="pt")
        inputs = {k: v.to(bundle.device) for k, v in inputs.items()}
        outputs = bundle.model(**inputs)
        probs_batch = torch.softmax(outputs.logits, dim=-1).detach().cpu().numpy()

    for idx, (box, crop, probs) in enumerate(zip(boxes, crops, probs_batch)):
        fake_p = float(probs[fake_idx]) if fake_idx < len(probs) else float(probs[0])
        real_p = float(probs[real_idx]) if real_idx < len(probs) else float(1.0 - fake_p)
        denom = fake_p + real_p
        if denom > 0:
            fake_p /= denom
            real_p /= denom

        predictions.append(
            FacePrediction(
                face_index=idx,
                box=box,
                fake_probability=round(fake_p, 4),
                real_probability=round(real_p, 4),
                predicted_label="Deepfake" if fake_p >= 0.5 else "Realism",
                entropy=round(_binary_entropy(fake_p), 4),
                crop_rgb=crop,
            )
        )
    return predictions
