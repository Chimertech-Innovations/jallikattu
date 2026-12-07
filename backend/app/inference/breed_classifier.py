"""Two-stage DINOv2-Small + LinearSVC ONNXRuntime CPU cattle breed classifier."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

from app.inference.onnx_runner import create_cpu_ort_session
from app.utils.logging_utils import logger


DEFAULT_BREED_MAPPING: Dict[int, str] = {
    0: "Other",
    1: "Bargur",
    2: "Kangayam",
    3: "Pulikulam",
    4: "Umblachery",
}


class BreedClassifier:
    """
    Runs sequential ONNXRuntime CPU inference matching the DINOv2-Small handover package:
      1) Resize shortest edge & center crop 224x224 RGB + ImageNet normalization
      2) dinov2_encoder.onnx -> 384-d L2-normalized CLS embedding
      3) breed_classifier.onnx -> predicted class index + softmax probabilities
    """

    def __init__(self, package_dir: Path) -> None:
        self.package_dir = package_dir
        self._lock = threading.RLock()
        self.encoder_path = package_dir / "models" / "dinov2_encoder.onnx"
        self.classifier_path = package_dir / "models" / "breed_classifier.onnx"
        self.prep_path = package_dir / "config" / "preprocessing_config.json"
        self.mapping_path = package_dir / "config" / "class_mapping.json"

        self.is_available = self.encoder_path.exists() and self.classifier_path.exists()
        self.names: Dict[int, str] = self._load_class_mapping()
        self.prep = self._load_preprocessing_config()

        self._mean = np.array(self.prep.get("image_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
        self._std = np.array(self.prep.get("image_std", [0.229, 0.224, 0.225]), dtype=np.float32)
        self._short_edge = int((self.prep.get("size") or {}).get("shortest_edge", 256))
        crop_cfg = self.prep.get("crop_size") or {}
        self._crop_h = int(crop_cfg.get("height", 224))
        self._crop_w = int(crop_cfg.get("width", 224))
        self._rescale = float(self.prep.get("rescale_factor", 1.0 / 255.0))

        self._encoder = None
        self._classifier = None
        self._enc_in = "pixel_values"
        self._clf_in = "embeddings"

        if self.is_available:
            self._encoder = create_cpu_ort_session(self.encoder_path)
            self._classifier = create_cpu_ort_session(self.classifier_path)
            self._enc_in = self._encoder.get_inputs()[0].name
            self._clf_in = self._classifier.get_inputs()[0].name
            logger.info(
                "Loaded DINOv2-Small Cattle Breed Classifier ONNXRuntime CPU models from %s (classes=%s)",
                package_dir,
                self.names,
            )

    def _load_class_mapping(self) -> Dict[int, str]:
        if self.mapping_path.exists():
            try:
                raw = json.loads(self.mapping_path.read_text(encoding="utf-8"))
                return {int(k): str(v) for k, v in raw.items()}
            except Exception as exc:
                logger.warning("Failed to load breed class_mapping.json: %s", exc)
        return dict(DEFAULT_BREED_MAPPING)

    def _load_preprocessing_config(self) -> Dict:
        if self.prep_path.exists():
            try:
                return json.loads(self.prep_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to load breed preprocessing_config.json: %s", exc)
        return {}

    def preprocess_pil(self, pil_img: Image.Image) -> np.ndarray:
        """Apply BitImageProcessor shortest-edge resize + 224x224 center crop + normalization."""
        rgb = pil_img.convert("RGB")
        w, h = rgb.size
        if w <= 0 or h <= 0:
            raise ValueError("Empty image provided to BreedClassifier")
        if w <= h:
            nw = self._short_edge
            nh = max(self._crop_h, int(round(h * (float(self._short_edge) / float(w)))))
        else:
            nh = self._short_edge
            nw = max(self._crop_w, int(round(w * (float(self._short_edge) / float(h)))))

        resized = rgb.resize((nw, nh), resample=Image.Resampling.BICUBIC)
        left = max(0, (nw - self._crop_w) // 2)
        top = max(0, (nh - self._crop_h) // 2)
        cropped = resized.crop((left, top, left + self._crop_w, top + self._crop_h))
        arr = np.asarray(cropped, dtype=np.float32) * self._rescale
        arr = (arr - self._mean) / self._std
        return np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)

    def predict_pil(self, pil_img: Image.Image) -> Tuple[Optional[str], Optional[float], Dict[str, float]]:
        """Run sequential encoder -> L2 normalize -> LinearSVC classifier inference."""
        if not self.is_available or self._encoder is None or self._classifier is None:
            return None, None, {}

        tensor = self.preprocess_pil(pil_img)
        with self._lock:
            emb = self._encoder.run(None, {self._enc_in: tensor})[0]
            norm = np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-12)
            emb_norm = (emb / norm).astype(np.float32)
            labels_out, scores_out = self._classifier.run(None, {self._clf_in: emb_norm})

        pred_id = int(labels_out[0])
        raw_scores = np.asarray(scores_out[0], dtype=np.float64)
        # Convert LinearSVC decision margins cleanly to normalized confidence probabilities [0, 1]
        shifted = raw_scores - float(np.max(raw_scores))
        exp_s = np.exp(np.clip(shifted, -40.0, 40.0))
        probs = exp_s / float(np.sum(exp_s))

        prob_map = {
            self.names.get(idx, str(idx)): round(float(probs[idx]), 4)
            for idx in range(len(probs))
        }
        breed_name = self.names.get(pred_id, str(pred_id))
        conf = round(float(probs[pred_id]) if 0 <= pred_id < len(probs) else float(np.max(probs)), 4)
        return breed_name, conf, prob_map

    def predict_bgr(self, crop_bgr: np.ndarray) -> Tuple[Optional[str], Optional[float], Dict[str, float]]:
        """Predict cattle breed from an OpenCV BGR bull crop."""
        if crop_bgr is None or crop_bgr.size == 0:
            return None, None, {}
        pil_img = Image.fromarray(crop_bgr[:, :, ::-1])
        return self.predict_pil(pil_img)

    def predict_image_path(self, image_path: Path) -> Tuple[Optional[str], Optional[float], Dict[str, float]]:
        """Predict cattle breed from a saved image path."""
        if not image_path.exists():
            return None, None, {}
        with Image.open(image_path) as im:
            return self.predict_pil(im)
