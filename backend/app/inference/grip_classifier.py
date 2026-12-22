"""Plug-and-play DINOv2-Small 5-class Hold/Foul Grip Classifier hook.

Reuses the existing DINOv2-Small encoder (models/breed_classifier/dinov2_encoder.onnx)
with a trained 5-class head (models/grip_classifier/grip_classifier.onnx):
  0 - No_Contact
  1 - Valid_Hump_Hold
  2 - Foul_Tail_Hold
  3 - Foul_Horn_Hold
  4 - Foul_Hind_Leg_Hold

Gracefully remains inactive (is_available=False) until grip_classifier.onnx is trained
using scripts/train_grip_classifier.py.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from app.config import settings
from app.inference.onnx_runner import create_ort_session
from app.utils.logging_utils import logger

DEFAULT_GRIP_CLASSES: Dict[int, str] = {
    0: "No_Contact",
    1: "Valid_Hump_Hold",
    2: "Foul_Tail_Hold",
    3: "Foul_Horn_Hold",
    4: "Foul_Hind_Leg_Hold",
}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class GripClassifier:
    """Optional DINOv2-Small 5-class interaction verifier (auto-activates when ONNX head exists)."""

    def __init__(
        self,
        grip_dir: Optional[Path] = None,
        encoder_path: Optional[Path] = None,
    ) -> None:
        self.grip_dir = Path(grip_dir) if grip_dir is not None else settings.GRIP_MODEL_DIR
        self.classifier_path = self.grip_dir / "grip_classifier.onnx"
        self.mapping_path = self.grip_dir / "class_mapping.json"
        self.encoder_path = (
            Path(encoder_path)
            if encoder_path is not None
            else (settings.BREED_MODEL_DIR / "dinov2_encoder.onnx")
        )
        self.class_names: Dict[int, str] = dict(DEFAULT_GRIP_CLASSES)
        self._enc_session = None
        self._cls_session = None
        self._lock = threading.Lock()
        self._load_attempted = False

    @property
    def is_available(self) -> bool:
        return self.classifier_path.exists() and self.encoder_path.exists()

    def _ensure_loaded(self) -> bool:
        if self._enc_session is not None and self._cls_session is not None:
            return True
        if self._load_attempted:
            return False
        with self._lock:
            self._load_attempted = True
            if not self.is_available:
                return False
            try:
                if self.mapping_path.exists():
                    raw_map = json.loads(self.mapping_path.read_text(encoding="utf-8"))
                    self.class_names = {int(k): str(v) for k, v in raw_map.items()}
                self._enc_session = create_ort_session(self.encoder_path, prefer_gpu=True)
                enc_prov = (self._enc_session.get_providers() or ["CPUExecutionProvider"])[0]
                self._cls_session = create_ort_session(self.classifier_path, prefer_gpu=True)
                logger.info(
                    "Loaded DINOv2 5-class Grip Classifier from %s (provider=%s)",
                    self.classifier_path,
                    enc_prov,
                )
                return True
            except Exception as exc:
                logger.warning("Failed to load Grip Classifier ONNX: %s", exc)
                self._enc_session = None
                self._cls_session = None
                return False

    @staticmethod
    def _preprocess_crop(crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = 256.0 / max(1, min(h, w))
        nh, nw = max(224, int(round(h * scale))), max(224, int(round(w * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
        y0 = max(0, (nh - 224) // 2)
        x0 = max(0, (nw - 224) // 2)
        crop = resized[y0 : y0 + 224, x0 : x0 + 224].astype(np.float32) / 255.0
        norm = ((crop - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None, ...]
        return np.ascontiguousarray(norm, dtype=np.float32)

    def classify_interaction(
        self,
        frame_bgr: np.ndarray,
        bull_bbox: Tuple[float, float, float, float],
        tamer_bbox: Tuple[float, float, float, float],
    ) -> Optional[Tuple[str, float]]:
        """Classify a cropped bull+tamer interaction union; returns (class_name, prob) or None."""
        if not self._ensure_loaded() or self._enc_session is None or self._cls_session is None:
            return None
        fh, fw = frame_bgr.shape[:2]
        x1 = max(0, int(min(bull_bbox[0], tamer_bbox[0]) - 16))
        y1 = max(0, int(min(bull_bbox[1], tamer_bbox[1]) - 16))
        x2 = min(fw, int(max(bull_bbox[2], tamer_bbox[2]) + 16))
        y2 = min(fh, int(max(bull_bbox[3], tamer_bbox[3]) + 16))
        if x2 - x1 < 24 or y2 - y1 < 24:
            return None

        inp = self._preprocess_crop(frame_bgr[y1:y2, x1:x2])
        with self._lock:
            emb = self._enc_session.run(None, {self._enc_session.get_inputs()[0].name: inp})[0]
            logits = self._cls_session.run(None, {self._cls_session.get_inputs()[0].name: emb})[0][0]

        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        idx = int(np.argmax(probs))
        return self.class_names.get(idx, "No_Contact"), float(probs[idx])
