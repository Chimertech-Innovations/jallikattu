"""Custom YOLOv8 bull anatomy detector (hump, horn, tail, hind_legs)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.inference.model_manager import ModelManager
from app.inference.pose_detector import compute_iou
from app.utils.logging_utils import logger


EXPECTED_ANATOMY_LABELS = {"bull_hump", "bull_horn", "bull_tail", "bull_hind_legs"}

# Validated class-specific RF-DETR confidence thresholds (Supriya's benchmark)
RFDETR_CLASS_THRESHOLDS: Dict[str, float] = {
    "bull_hind_legs": 0.40,
    "bull_horn": 0.35,
    "bull_hump": 0.40,
    "bull_tail": 0.35,
}


def normalize_anatomy_label(raw_name: str) -> Optional[str]:
    norm = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
    if norm in EXPECTED_ANATOMY_LABELS:
        return norm
    if "hump" in norm:
        return "bull_hump"
    if "horn" in norm:
        return "bull_horn"
    if "tail" in norm:
        return "bull_tail"
    if "hind" in norm or "leg" in norm:
        return "bull_hind_legs"
    return None


@dataclass
class AnatomyDetection:
    label: str  # bull_hump | bull_horn | bull_tail | bull_hind_legs
    raw_class_name: str
    class_id: int
    conf: float
    bbox: Tuple[float, float, float, float]
    bull_id: Optional[str] = None


def box_containment_ratio(inner: Tuple[float, float, float, float], outer: Tuple[float, float, float, float]) -> float:
    """Fraction of inner box area contained inside outer box."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_inner = max(1.0, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area_inner


class AnatomyDetector:
    """Loads models/best.pt dynamically via model.names; never fabricates detections when absent."""

    def __init__(self, model_manager: ModelManager, model_name: Optional[str] = None) -> None:
        self.model_manager = model_manager
        self.model_name = model_name
        self.model = model_manager.load_model("anatomy", model_name)
        self.class_map: Dict[int, str] = {}
        self.raw_names: Dict[int, str] = {}
        self._inspect_class_mapping()

    def _inspect_class_mapping(self) -> None:
        if self.model is None:
            return
        names = getattr(self.model, "names", {}) or {}
        self.raw_names = {int(k): str(v) for k, v in names.items()}
        for cid, raw_name in self.raw_names.items():
            mapped = normalize_anatomy_label(raw_name)
            if mapped:
                self.class_map[cid] = mapped
        if not self.class_map:
            logger.warning(
                "Anatomy model loaded (%s), but no expected bull anatomy labels found in model.names=%s",
                self.model_name or "best.pt",
                self.raw_names,
            )

    @property
    def is_available(self) -> bool:
        return self.model is not None and len(self.class_map) > 0

    @property
    def has_foul_classes(self) -> bool:
        return any(
            lbl in ("bull_horn", "bull_tail", "bull_hind_legs")
            for lbl in self.class_map.values()
        )

    @property
    def is_rfdetr(self) -> bool:
        return bool(getattr(self.model, "is_rfdetr", False))

    @property
    def last_inference_ms(self) -> float:
        return float(getattr(self.model, "last_inference_ms", 0.0))

    @property
    def active_thresholds(self) -> Dict[str, float]:
        model_th = getattr(self.model, "class_thresholds", None)
        if isinstance(model_th, dict) and model_th:
            return model_th
        return RFDETR_CLASS_THRESHOLDS

    def detect(
        self,
        frame: np.ndarray,
        conf: float,
        imgsz: int,
        device: str,
        offset_xy: Tuple[int, int] = (0, 0),
    ) -> Tuple[List[AnatomyDetection], str]:
        if not self.is_available or self.model is None:
            return [], device

        ox, oy = offset_xy
        fh, fw = frame.shape[:2]
        frame_area = float(max(1, fh * fw))
        detections: List[AnatomyDetection] = []
        if self.is_rfdetr:
            cls_thresholds = self.active_thresholds
            min_rf_conf = min(cls_thresholds.values()) if cls_thresholds else conf
            raw_boxes, used_device = self.model.predict_boxes(
                frame, conf=max(conf, min_rf_conf), device=device
            )
            for (x1, y1, x2, y2), score, cid in raw_boxes:
                label = self.class_map.get(int(cid))
                if not label:
                    continue
                class_min_conf = max(conf, cls_thresholds.get(label, conf))
                if float(score) < class_min_conf:
                    continue
                # Ignore tiny lower-left TV broadcast bull overlay logos on full-frame scans
                if ox == 0 and oy == 0:
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    a_frac = ((x2 - x1) * (y2 - y1)) / frame_area
                    if a_frac < 0.015 and cx < fw * 0.28 and cy > fh * 0.72:
                        continue
                detections.append(
                    AnatomyDetection(
                        label=label,
                        raw_class_name=self.raw_names.get(int(cid), label),
                        class_id=int(cid),
                        conf=float(score),
                        bbox=(x1 + ox, y1 + oy, x2 + ox, y2 + oy),
                    )
                )
            return detections, used_device

        results, used_device = self.model_manager.predict_with_oom_fallback(
            self.model, frame, conf=conf, imgsz=imgsz, device=device
        )
        if not results:
            return detections, used_device

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections, used_device

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)

        for bbox, score, cid in zip(xyxy_arr, conf_arr, cls_arr):
            label = self.class_map.get(int(cid))
            if not label:
                continue
            detections.append(
                AnatomyDetection(
                    label=label,
                    raw_class_name=self.raw_names.get(int(cid), label),
                    class_id=int(cid),
                    conf=float(score),
                    bbox=(
                        float(bbox[0]) + ox,
                        float(bbox[1]) + oy,
                        float(bbox[2]) + ox,
                        float(bbox[3]) + oy,
                    ),
                )
            )
        return detections, used_device

    def detect_in_roi(
        self,
        frame: np.ndarray,
        roi_bbox: Tuple[int, int, int, int],
        conf: float,
        imgsz: int,
        device: str,
    ) -> Tuple[List[AnatomyDetection], str]:
        """Run anatomy detection tightly around active bull ROI for speed and local detail."""
        x1, y1, x2, y2 = roi_bbox
        if x2 <= x1 + 20 or y2 <= y1 + 20:
            return [], device
        crop = frame[y1:y2, x1:x2]
        return self.detect(crop, conf=conf, imgsz=imgsz, device=device, offset_xy=(x1, y1))


def associate_anatomy_to_bulls(
    anatomies: List[AnatomyDetection], tracked_bulls: List[Dict]
) -> List[AnatomyDetection]:
    """Associate each anatomy detection (including multiple horns) to its corresponding tracked bull."""
    for anat in anatomies:
        ax = (anat.bbox[0] + anat.bbox[2]) / 2.0
        ay = (anat.bbox[1] + anat.bbox[3]) / 2.0
        best_bull_id: Optional[str] = None
        best_score = 0.0
        for bull in tracked_bulls:
            bx1, by1, bx2, by2 = bull["bbox"]
            # Expanded bull box for anatomy association: stretched tails extend up to ~65% behind rump
            bw, bh = bx2 - bx1, by2 - by1
            margin_x = 0.65 * bw if anat.label == "bull_tail" else 0.25 * bw
            margin_y = 0.30 * bh if anat.label == "bull_tail" else 0.18 * bh
            expanded = (bx1 - margin_x, by1 - margin_y, bx2 + margin_x, by2 + margin_y)
            contain = box_containment_ratio(anat.bbox, expanded)
            iou = compute_iou(anat.bbox, bull["bbox"])
            center_inside = expanded[0] <= ax <= expanded[2] and expanded[1] <= ay <= expanded[3]
            score = contain + iou + (0.25 if center_inside else 0.0)
            if score > best_score and (contain >= 0.20 or center_inside or iou >= 0.03):
                best_score = score
                best_bull_id = bull["bull_id"]
        anat.bull_id = best_bull_id
    return anatomies
