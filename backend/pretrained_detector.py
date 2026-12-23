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


def _face_or_image(image: Image.Image) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = _face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48)
    )
    if len(faces):
        x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
        pad_x, pad_y = int(w * 0.18), int(h * 0.18)
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(rgb.shape[1], x + w + pad_x), min(rgb.shape[0], y + h + pad_y)
        return Image.fromarray(rgb[y0:y1, x0:x1])
    return image.convert("RGB")


@torch.inference_mode()
def _score_image(image: Image.Image) -> dict:
    model = _load_model()
    crop = _face_or_image(image)
    x = _transform(crop).unsqueeze(0)
    p_real = float(model(x).reshape(-1)[0].item())
    p_fake = 1.0 - p_real
    label = "Real" if p_real >= 0.5 else "AI Generated (Fake)"
    return {
        "label_id": 0 if p_real >= 0.5 else 1,
        "label": label,
        "confidence": max(p_real, p_fake),
        "fake_probability": p_fake,
        "real_probability": p_real,
        "decision_threshold": 0.5,
        "model": "DeepShield EfficientNet-B4",
        "input_scope": "largest detected face" if crop.size != image.size else "full image (no face detected)",
        "uncertainty_std": 0.0,
    }


def predict_image_bytes(raw: bytes) -> dict:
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
            probs.append(float(result["fake_probability"]))
        cap.release()
        if not probs:
            raise ValueError("No frames could be extracted from the video.")
        p_fake = float(np.mean(probs))
        return {
            "label_id": 1 if p_fake >= 0.5 else 0,
            "label": "AI Generated (Fake)" if p_fake >= 0.5 else "Real",
            "confidence": max(p_fake, 1.0 - p_fake),
            "fake_probability": p_fake,
            "decision_threshold": 0.5,
            "model": "DeepShield EfficientNet-B4 (sampled-frame aggregation)",
            "frames_analyzed": len(probs),
            "frame_fake_probabilities": probs,
            "note": "Frame-level face detector; not a temporal video model. Scores are indicative, not proof.",
            "uncertainty_std": float(np.std(probs)),
        }
    finally:
        Path(path).unlink(missing_ok=True)
