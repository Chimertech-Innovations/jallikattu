"""RF-DETR (.pth / exported .onnx) model wrapper exposing unified anatomy & foul detection interface."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

from app.utils.logging_utils import logger

DEFAULT_RFDETR_NAMES: Dict[int, str] = {
    0: "bull_hind_legs",
    1: "bull_horn",
    2: "bull_hump",
    3: "bull_tail",
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class RFDETRDetectorWrapper:
    """
    Thread-safe wrapper around RF-DETR checkpoints (.pth) such as rfdetr_large_v1.pth
    (and sibling ONNXRuntime exports such as rfdetr_large_v1.onnx for fast CPU inference).
    Trained for bull_hind_legs, bull_horn, bull_hump, and bull_tail detection.
    """

    def __init__(self, checkpoint_path: Path, resolution: int = 704, device: str = "cpu") -> None:
        self.checkpoint_path = checkpoint_path
        self.resolution = resolution
        self.requested_device = device
        self._lock = threading.RLock()
        self.is_rfdetr = True

        self._ort_session: Optional[Any] = None
        self._ort_input_name: Optional[str] = None
        self._ort_hw: Tuple[int, int] = (resolution, resolution)
        self._model: Optional[Any] = None
        self.class_thresholds: Dict[str, float] = {}
        self.active_provider: str = "CPUExecutionProvider"
        self.last_inference_ms: float = 0.0

        onnx_candidate = (
            checkpoint_path
            if checkpoint_path.suffix.lower() == ".onnx"
            else checkpoint_path.with_suffix(".onnx")
        )
        prefer_gpu = "cpu" not in str(device).lower()

        if onnx_candidate.exists():
            try:
                from app.inference.onnx_runner import create_ort_session

                self._ort_session = create_ort_session(onnx_candidate, prefer_gpu=prefer_gpu)
                self.active_provider = (
                    self._ort_session.get_providers() or ["CPUExecutionProvider"]
                )[0]
                inp = self._ort_session.get_inputs()[0]
                self._ort_input_name = inp.name
                shape = inp.shape
                if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                    self._ort_hw = (int(shape[2]), int(shape[3]))
                self.names, self.class_thresholds = self._load_labels_and_thresholds(onnx_candidate)
                self.num_classes = len(self.names)
                logger.info(
                    "Loaded RF-DETR-Large ONNXRuntime model from %s (provider=%s, input=%s, names=%s, thresholds=%s)",
                    onnx_candidate,
                    self.active_provider,
                    self._ort_hw,
                    self.names,
                    self.class_thresholds,
                )
                return
            except Exception as exc:
                if checkpoint_path.suffix.lower() == ".onnx":
                    raise
                logger.warning(
                    "Failed to load RF-DETR ONNX (%s), falling back to PyTorch checkpoint: %s",
                    onnx_candidate.name,
                    exc,
                )
                self._ort_session = None

        rf_device = "cuda" if ("cuda" in str(device).lower() and torch.cuda.is_available()) else "cpu"

        self.num_classes = self._inspect_num_classes(checkpoint_path)

        from rfdetr import RFDETRLarge

        self._model = RFDETRLarge(
            pretrain_weights=str(checkpoint_path),
            num_classes=self.num_classes,
            resolution=resolution,
            device=rf_device,
            trust_checkpoint=True,
        )
        raw_names = getattr(self._model, "class_names", None) or []
        if isinstance(raw_names, dict):
            self.names = {int(k): str(v) for k, v in raw_names.items()}
        elif raw_names:
            self.names = {idx: str(name) for idx, name in enumerate(raw_names)}
        else:
            self.names = self._load_labels(checkpoint_path)
        logger.info(
            "Loaded RF-DETR-Large PyTorch model from %s (device=%s, names=%s)",
            checkpoint_path,
            rf_device,
            self.names,
        )

    @classmethod
    def _load_labels_and_thresholds(
        cls, model_path: Path
    ) -> Tuple[Dict[int, str], Dict[str, float]]:
        names = cls._load_labels(model_path)
        thresholds: Dict[str, float] = {}
        ct_path = model_path.parent / "class_thresholds.json"
        if ct_path.exists():
            try:
                data = json.loads(ct_path.read_text(encoding="utf-8"))
                if isinstance(data.get("classes"), list) and data["classes"]:
                    names = {idx: str(c) for idx, c in enumerate(data["classes"])}
                if isinstance(data.get("thresholds"), dict):
                    thresholds = {str(k): float(v) for k, v in data["thresholds"].items()}
            except Exception:
                pass
        return names, thresholds

    @classmethod
    def _load_labels(cls, checkpoint_path: Path) -> Dict[int, str]:
        labels_path = checkpoint_path.with_suffix(".labels.json")
        if labels_path.exists():
            try:
                data = json.loads(labels_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data:
                    return {int(k): str(v) for k, v in data.items()}
            except Exception:
                pass
        return dict(DEFAULT_RFDETR_NAMES)

    @staticmethod
    def _inspect_num_classes(checkpoint_path: Path) -> int:
        try:
            ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                mc = ckpt.get("model_config") or {}
                if isinstance(mc, dict) and mc.get("num_classes"):
                    return int(mc["num_classes"])
                state = ckpt.get("model") or ckpt.get("state_dict") or {}
                if isinstance(state, dict) and "class_embed.weight" in state:
                    return max(1, int(state["class_embed.weight"].shape[0]) - 1)
        except Exception:
            pass
        return 4

    def predict_boxes(
        self, frame_bgr: np.ndarray, conf: float = 0.30, device: str = "cpu"
    ) -> Tuple[List[Tuple[Tuple[float, float, float, float], float, int]], str]:
        """Run RF-DETR inference on a BGR numpy frame and return (xyxy, score, class_id) list."""
        if self._ort_session is not None and self._ort_input_name is not None:
            import time

            t0 = time.perf_counter()
            fh, fw = frame_bgr.shape[:2]
            ih, iw = self._ort_hw
            rgb_resized = cv2.cvtColor(
                cv2.resize(frame_bgr, (iw, ih), interpolation=cv2.INTER_LINEAR),
                cv2.COLOR_BGR2RGB,
            ).astype(np.float32) / 255.0
            norm = np.ascontiguousarray(
                ((rgb_resized - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(2, 0, 1)[None],
                dtype=np.float32,
            )
            with self._lock:
                dets_arr, logits_arr = self._ort_session.run(None, {self._ort_input_name: norm})
            self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
            boxes_norm = dets_arr[0]
            fg_logits = logits_arr[0][:, : self.num_classes]
            probs = 1.0 / (1.0 + np.exp(-np.clip(fg_logits, -40.0, 40.0)))
            scores = probs.max(axis=1)
            cids = probs.argmax(axis=1)
            keep = np.where(scores >= float(conf))[0]
            boxes_out: List[Tuple[Tuple[float, float, float, float], float, int]] = []
            for idx in keep:
                cx, cy, bw, bh = [float(v) for v in boxes_norm[int(idx)]]
                x1 = max(0.0, min(float(fw), (cx - bw * 0.5) * fw))
                y1 = max(0.0, min(float(fh), (cy - bh * 0.5) * fh))
                x2 = max(x1, min(float(fw), (cx + bw * 0.5) * fw))
                y2 = max(y1, min(float(fh), (cy + bh * 0.5) * fh))
                boxes_out.append(((x1, y1, x2, y2), float(scores[int(idx)]), int(cids[int(idx)])))
            used_dev = "cuda:0" if "CUDA" in self.active_provider else "cpu"
            return boxes_out, used_dev

        rgb = frame_bgr[:, :, ::-1]
        pil_img = Image.fromarray(rgb)
        with self._lock:
            try:
                det = self._model.predict(pil_img, threshold=float(conf))
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and device != "cpu":
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    det = self._model.predict(pil_img, threshold=float(conf))
                    device = "cpu"
                else:
                    raise

        if det is None or getattr(det, "xyxy", None) is None or len(det.xyxy) == 0:
            return [], device

        boxes_out = []
        confs = det.confidence if getattr(det, "confidence", None) is not None else [1.0] * len(det.xyxy)
        cids = det.class_id if getattr(det, "class_id", None) is not None else [0] * len(det.xyxy)
        for box, score, cid in zip(det.xyxy, confs, cids):
            x1, y1, x2, y2 = [float(v) for v in box]
            boxes_out.append(((x1, y1, x2, y2), float(score), int(cid)))
        return boxes_out, device
