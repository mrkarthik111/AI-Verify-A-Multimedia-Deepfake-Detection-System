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
import onnxruntime as ort
from transformers import AutoImageProcessor
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms

logger = logging.getLogger(__name__)

REPO_ID = "Yashikaysn29/deepshield"
IMAGE_REPO_ID = "Tamarillo/ai-image-forensics-guard-small"
_model = None
_image_session = None
_image_processor = None


def model_is_loaded() -> bool:
    """Whether the unified whole-image AI detector is loaded."""
    return _image_session is not None


def _load_image_detector():
    """Load the general whole-image SigLIP2 ONNX classifier on first image request."""
    global _image_session, _image_processor
    if _image_session is not None and _image_processor is not None:
        return _image_processor, _image_session
    logger.info("Loading whole-image AI forensics model (first request may take time)")
    processor = AutoImageProcessor.from_pretrained(IMAGE_REPO_ID)
    model_path = hf_hub_download(repo_id=IMAGE_REPO_ID, filename="onnx/model_fp16.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(model_path, sess_options=options, providers=["CPUExecutionProvider"])
    _image_processor, _image_session = processor, session
    logger.info("Loaded Tamarillo whole-image AI forensics ONNX model")
    return _image_processor, _image_session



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


def _face_crop(image: Image.Image):
    """Return the largest detected face crop; this checkpoint is face-image specific."""
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = _face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48)
    )
    if not len(faces):
        return None
    x, y, w, h = max(faces, key=lambda box: int(box[2]) * int(box[3]))
    pad_x, pad_y = int(w * 0.18), int(h * 0.18)
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(rgb.shape[1], x + w + pad_x), min(rgb.shape[0], y + h + pad_y)
    return Image.fromarray(rgb[y0:y1, x0:x1])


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
    """Classify the entire image, not a detected face crop."""
    with Image.open(io.BytesIO(raw)) as source:
        image = source.convert("RGB")
    processor, session = _load_image_detector()
    pixels = processor(images=image, return_tensors="np")["pixel_values"].astype(np.float32)
    logits = session.run(None, {session.get_inputs()[0].name: pixels})[0][0]
    scaled = logits / 1.1704
    probs = np.exp(scaled - np.max(scaled))
    probs = probs / np.sum(probs)
    p_ai, p_human = float(probs[0]), float(probs[1])
    if p_ai >= 0.3936:
        label_id, label, confidence = 1, "Likely AI-generated", p_ai
        reason = "Whole-image model found an AI-generation signal. This is screening, not proof."
    elif p_ai <= 0.05:
        label_id, label, confidence = 0, "Likely human-created", p_human
        reason = "Whole-image model found a human-image signal. This does not prove authenticity or lack of editing."
    else:
        label_id, label, confidence = -1, "Inconclusive", 0.5
        reason = "The whole-image model score is inside the conservative review band."
    return {
        "label_id": label_id, "label": label, "confidence": confidence,
        "fake_probability": p_ai, "real_probability": p_human,
        "decision_threshold": 0.3936, "decision_band": [0.05, 0.3936],
        "model": "Tamarillo SigLIP2 whole-image AI forensics (ONNX)",
        "input_scope": "entire image; not face-crop-only", "reason": reason,
        "uncertainty_std": 0.0,
    }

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
