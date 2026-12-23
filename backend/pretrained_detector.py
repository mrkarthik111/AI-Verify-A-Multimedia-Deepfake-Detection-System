"""Inference adapter for the published DeepShield EfficientNet-B4 checkpoint.

Model card: https://huggingface.co/Yashikaysn29/deepshield
The model is trained for face images. For videos, we sample frames and score
face crops; this is frame aggregation, not a temporal deepfake model.
"""
from __future__ import annotations

import io
import logging
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import timm
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms

logger = logging.getLogger(__name__)

REPO_ID = "Yashikaysn29/deepshield"
_model = None


def model_is_loaded() -> bool:
    """Expose whether the legacy face screening model is resident."""
    return _model is not None

_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
_face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


class DeepfakeDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b4", pretrained=False, num_classes=0)
        self.classifier = nn.Sequential(
            nn.Linear(self.backbone.num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


def _load_model():
    global _model
    if _model is not None:
        return _model
    torch.set_num_threads(1)
    weight_path = hf_hub_download(repo_id=REPO_ID, filename="best_model.pth")
    model = DeepfakeDetector()
    state = torch.load(weight_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    _model = model
    logger.info("Loaded pretrained DeepShield EfficientNet-B4 checkpoint")
    return _model


def _face_crops(image: Image.Image, max_faces: int = 5):
    """Detect several usable faces, not just the largest one."""
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Haar detection is less reliable on small uploads; upscale modestly.
    scale = min(2.0, max(1.0, 640.0 / max(gray.shape)))
    if scale > 1.0:
        gray_detect = cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
    else:
        gray_detect = gray

    faces = _face_detector.detectMultiScale(
        gray_detect,
        scaleFactor=1.08,
        minNeighbors=4,
        minSize=(40, 40),
    )
    if len(faces) == 0:
        return []

    # Keep the largest distinct detections and map coordinates back to source.
    faces = sorted(faces, key=lambda box: int(box[2]) * int(box[3]), reverse=True)
    crops = []
    accepted = []
    h_img, w_img = rgb.shape[:2]
    for x, y, w, h in faces:
        x, y, w, h = [int(round(v / scale)) for v in (x, y, w, h)]
        # Suppress near-duplicate nested detections.
        cx, cy = x + w / 2, y + h / 2
        if any(
            abs(cx - acx) < 0.35 * max(w, aw)
            and abs(cy - acy) < 0.35 * max(h, ah)
            for acx, acy, aw, ah in accepted
        ):
            continue
        accepted.append((cx, cy, w, h))
        pad_x, pad_y = int(w * 0.25), int(h * 0.25)
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(w_img, x + w + pad_x), min(h_img, y + h + pad_y)
        if x1 > x0 and y1 > y0:
            crops.append(Image.fromarray(rgb[y0:y1, x0:x1]))
        if len(crops) >= max_faces:
            break
    return crops

@torch.inference_mode()
def _score_image(image: Image.Image) -> dict:
    model = _load_model()
    crops = _face_crops(image, max_faces=5)
    if not crops:
        return {
            "label_id": -1,
            "label": "Inconclusive",
            "confidence": 0.5,
            "fake_probability": 0.5,
            "real_probability": 0.5,
            "decision_threshold": 0.5,
            "model": "DeepShield EfficientNet-B4",
            "input_scope": "unsupported: no detectable face",
            "faces_detected": 0,
            "reason": "This model is trained for face images. No face was detected, so this image cannot be assessed by this model.",
            "uncertainty_std": 0.0,
        }

    # Batch all detected faces through one forward pass.
    batch = torch.stack([_transform(crop) for crop in crops], dim=0)
    p_real_values = model(batch).reshape(-1).detach().cpu().numpy().astype(float)
    p_fake_values = 1.0 - p_real_values
    # Average across faces so one incidental crop does not dominate the image's
    # face-screening summary. These remain face-level scores, not image truth.
    p_fake = float(np.mean(p_fake_values))
    p_real = 1.0 - p_fake
    label_id, label = _decision(p_fake)
    return {
        "label_id": label_id,
        "label": label,
        "confidence": max(p_real, p_fake) if label_id >= 0 else 0.5,
        "fake_probability": p_fake,
        "real_probability": p_real,
        "face_fake_probabilities": [round(float(v), 4) for v in p_fake_values],
        "faces_detected": len(crops),
        "decision_threshold": 0.5,
        "decision_band": [0.35, 0.65],
        "model": "DeepShield EfficientNet-B4",
        "input_scope": "detected face crops (up to five)",
        "uncertainty_std": float(np.std(p_fake_values)),
        "reason": "Aggregated score across detected faces only; this is not a verified whole-image authenticity classification.",
    }


def predict_image_bytes(raw: bytes) -> dict:
    """Screen all detected faces; never claim whole-image authenticity."""
    with Image.open(io.BytesIO(raw)) as image:
        return _score_image(image)


def _decision(p_fake: float):
    """Conservative abstention band; thresholds require dataset-specific calibration."""
    if p_fake >= 0.65:
        return 1, "AI Generated (Fake)"
    if p_fake <= 0.35:
        return 0, "Real"
    return -1, "Inconclusive"


@torch.inference_mode()
def _score_image(image: Image.Image) -> dict:
    model = _load_model()
    crop = _face_crop(image)
    if crop is None:
        return {
            "label_id": -1,
            "label": "Inconclusive",
            "confidence": 0.5,
            "fake_probability": 0.5,
            "real_probability": 0.5,
            "decision_threshold": 0.5,
            "model": "DeepShield EfficientNet-B4",
            "input_scope": "unsupported: no detectable face",
            "reason": "This checkpoint is trained for face images. No face was detected, so it cannot reliably assess this image.",
            "uncertainty_std": 0.0,
        }
    x = _transform(crop).unsqueeze(0)
    p_real = float(model(x).reshape(-1)[0].item())
    p_fake = 1.0 - p_real
    label_id, label = _decision(p_fake)
    return {
        "label_id": label_id,
        "label": label,
        "confidence": max(p_real, p_fake) if label_id >= 0 else 0.5,
        "fake_probability": p_fake,
        "real_probability": p_real,
        "decision_threshold": 0.5,
        "decision_band": [0.35, 0.65],
        "model": "DeepShield EfficientNet-B4",
        "input_scope": "largest detected face",
        "uncertainty_std": 0.0,
    }


def predict_image_bytes(raw: bytes) -> dict:
    """Run lightweight legacy face screening; never claim whole-image authenticity."""
    with Image.open(io.BytesIO(raw)) as image:
        return _score_image(image)

def predict_video_bytes(raw: bytes, suffix: str = ".mp4", max_frames: int = 12) -> dict:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".mp4") as f:
        f.write(raw)
        path = f.name
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError("Could not decode this video file.")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total <= 0:
            cap.release()
            raise ValueError("The video contains no readable frames.")
        indices = np.linspace(0, max(total - 1, 0), min(max_frames, total), dtype=int)
        probs = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = _score_image(Image.fromarray(rgb))
            if result.get("input_scope") == "largest detected face":
                probs.append(float(result["fake_probability"]))
        cap.release()
        if len(probs) < 3:
            return {
                "label_id": -1,
                "label": "Inconclusive",
                "confidence": 0.5,
                "fake_probability": 0.5,
                "decision_threshold": 0.5,
                "model": "DeepShield EfficientNet-B4 (sampled-frame aggregation)",
                "frames_analyzed": len(indices),
                "face_frames_analyzed": len(probs),
                "reason": "Fewer than three sampled frames contained a detectable face. This face-focused model cannot reliably assess this video.",
                "uncertainty_std": 0.0,
            }
        p_fake = float(np.mean(probs))
        label_id, label = _decision(p_fake)
        return {
            "label_id": label_id,
            "label": label,
            "confidence": max(p_fake, 1.0 - p_fake) if label_id >= 0 else 0.5,
            "fake_probability": p_fake,
            "decision_threshold": 0.5,
            "decision_band": [0.35, 0.65],
            "model": "DeepShield EfficientNet-B4 (sampled-frame aggregation)",
            "frames_analyzed": len(indices),
            "face_frames_analyzed": len(probs),
            "frame_fake_probabilities": probs,
            "note": "Sampled face-frame analysis only; this is not a temporal video model. Scores are indicative, not proof.",
            "uncertainty_std": float(np.std(probs)),
        }
    finally:
        Path(path).unlink(missing_ok=True)
