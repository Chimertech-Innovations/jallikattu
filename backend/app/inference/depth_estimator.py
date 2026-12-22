"""Monocular 3D relative depth estimation via Depth Anything V2 Small (ONNX).

Used on candidate foul frames (bull_horn, bull_tail, bull_hind_legs) to reject
2D camera-angle parallax illusions where a tamer running behind or in front of
the bull visually overlaps a bull body part in 2D without sharing its 3D depth plane.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from app.config import settings
from app.inference.onnx_runner import create_ort_session
from app.utils.logging_utils import logger

DEPTH_INPUT_SIZE = 280  # Multiple of 14 (ViT-S/14); ~265ms CPU / ~8ms CUDA
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_MAX_FOUL_DEPTH_DIFF = 0.24


class DepthEstimator:
    """Lazy-loaded ONNX Depth Anything V2 Small estimator with per-frame caching."""

    def __init__(self, model_dir: Optional[Path] = None, input_size: int = DEPTH_INPUT_SIZE) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else settings.DEPTH_MODEL_DIR
        self.model_path = self.model_dir / "depth_anything_v2_small.onnx"
        self.input_size = max(140, (int(input_size) // 14) * 14)
        self._session = None
        self._input_name: str = "pixel_values"
        self.active_provider: str = "unavailable"
        self.last_inference_ms: float = 0.0
        self._lock = threading.Lock()
        self._cached_frame_idx: int = -1
        self._cached_depth_map: Optional[np.ndarray] = None
        self._load_attempted: bool = False

    @property
    def is_available(self) -> bool:
        return self.model_path.exists()

    def _ensure_loaded(self) -> bool:
        if self._session is not None:
            return True
        if self._load_attempted:
            return False
        with self._lock:
            if self._session is not None:
                return True
            self._load_attempted = True
            if not self.model_path.exists():
                return False
            try:
                sess = create_ort_session(self.model_path, prefer_gpu=True)
                provider = (sess.get_providers() or ["CPUExecutionProvider"])[0]
                self._session = sess
                self._input_name = sess.get_inputs()[0].name
                self.active_provider = provider
                logger.info(
                    "Loaded Depth Anything V2 Small ONNX from %s (provider=%s, size=%dx%d)",
                    self.model_path,
                    provider,
                    self.input_size,
                    self.input_size,
                )
                return True
            except Exception as exc:
                logger.warning("Failed to load Depth Anything V2 Small ONNX: %s", exc)
                self._session = None
                return False

    def estimate_depth_map(self, frame_bgr: np.ndarray, frame_index: int) -> Optional[np.ndarray]:
        """Return normalized [0, 1] relative depth map (higher = closer to camera), cached per frame."""
        if frame_index == self._cached_frame_idx and self._cached_depth_map is not None:
            return self._cached_depth_map
        if not self._ensure_loaded() or self._session is None:
            return None

        t0 = time.perf_counter()
        fh, fw = frame_bgr.shape[:2]
        resized = cv2.resize(
            frame_bgr, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = ((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None, ...]
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)

        with self._lock:
            raw_depth = self._session.run(None, {self._input_name: tensor})[0][0]

        d_min = float(np.min(raw_depth))
        d_max = float(np.max(raw_depth))
        norm_depth = (raw_depth - d_min) / max(1e-6, d_max - d_min)
        depth_full = cv2.resize(norm_depth.astype(np.float32), (fw, fh), interpolation=cv2.INTER_LINEAR)

        self.last_inference_ms = (time.perf_counter() - t0) * 1000.0
        self._cached_frame_idx = frame_index
        self._cached_depth_map = depth_full
        return depth_full

    @staticmethod
    def _sample_torso_depth(depth_map: np.ndarray, bbox: Tuple[float, float, float, float]) -> Optional[float]:
        fh, fw = depth_map.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        cx1 = max(0, min(fw - 1, int(x1 + 0.25 * bw)))
        cx2 = max(cx1 + 1, min(fw, int(x1 + 0.75 * bw)))
        cy1 = max(0, min(fh - 1, int(y1 + 0.20 * bh)))
        cy2 = max(cy1 + 1, min(fh, int(y1 + 0.60 * bh)))
        patch = depth_map[cy1:cy2, cx1:cx2]
        if patch.size == 0:
            return None
        return float(np.median(patch))

    def is_same_depth_plane(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
        tamer_bbox: Tuple[float, float, float, float],
        bull_bbox: Tuple[float, float, float, float],
        max_diff: float = DEFAULT_MAX_FOUL_DEPTH_DIFF,
    ) -> Tuple[bool, float]:
        """Return (is_same_3d_plane, normalized_depth_diff). Fails open if depth model unavailable."""
        if not self.is_available:
            return True, 0.0
        dmap = self.estimate_depth_map(frame_bgr, frame_index)
        if dmap is None:
            return True, 0.0
        d_tamer = self._sample_torso_depth(dmap, tamer_bbox)
        d_bull = self._sample_torso_depth(dmap, bull_bbox)
        if d_tamer is None or d_bull is None:
            return True, 0.0
        diff = abs(d_tamer - d_bull)
        return diff <= max_diff, round(diff, 3)
