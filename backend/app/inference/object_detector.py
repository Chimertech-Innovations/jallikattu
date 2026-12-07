"""Object detector for people and cattle (bull proxy / custom bull detector)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.inference.model_manager import ModelManager
from app.schemas.models import PolygonRegion


PERSON_CLASS_NAMES = {"person", "tamer", "human"}
CATTLE_CLASS_NAMES = {"cow", "bull", "cattle", "ox", "jallikattu_bull"}
# Fallback quadruped labels COCO YOLOv8 sometimes assigns to a charging/clung bull;
# NEVER used to create new bulls — only used to continue an already-active bull track.
QUADRUPED_CONTINUATION_NAMES = {"horse", "elephant", "bear", "sheep", "dog"}


@dataclass
class ObjectDetection:
    category: str  # "bull" or "person"
    class_id: int
    class_name: str
    conf: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2


def point_in_polygon(px: float, py: float, polygon: PolygonRegion, width: int, height: int) -> bool:
    if not polygon.enabled or len(polygon.points) < 3:
        return False
    pts = np.array([[p.x * width, p.y * height] for p in polygon.points], dtype=np.float32)
    return cv2.pointPolygonTest(pts, (float(px), float(py)), False) >= 0


class ObjectDetector:
    """Detects persons and cattle/bulls using YOLOv8 and filters excluded logo regions."""

    def __init__(self, model_manager: ModelManager, model_name: Optional[str] = None) -> None:
        self.model_manager = model_manager
        self.model_name = model_name
        self.model = model_manager.load_model("object", model_name)
        self.person_ids: List[int] = []
        self.cattle_ids: List[int] = []
        self.quadruped_ids: List[int] = []
        self._resolve_class_ids()

    def _resolve_class_ids(self) -> None:
        if self.model is None:
            return
        names: Dict[int, str] = getattr(self.model, "names", {}) or {}
        self.person_ids = []
        self.cattle_ids = []
        self.quadruped_ids = []
        for cid, cname in names.items():
            norm = str(cname).strip().lower()
            if norm in PERSON_CLASS_NAMES:
                self.person_ids.append(int(cid))
            elif norm in CATTLE_CLASS_NAMES:
                self.cattle_ids.append(int(cid))
            elif norm in QUADRUPED_CONTINUATION_NAMES:
                self.quadruped_ids.append(int(cid))

    @property
    def is_available(self) -> bool:
        return self.model is not None

    def detect(
        self,
        frame: np.ndarray,
        conf: float,
        imgsz: int,
        device: str,
        logo_exclusions: Optional[List[PolygonRegion]] = None,
    ) -> Tuple[List[ObjectDetection], List[ObjectDetection], str]:
        """Return (bull_detections, person_detections, actual_device_used)."""
        bulls, persons, _, used_device = self.detect_with_fallbacks(
            frame, conf=conf, imgsz=imgsz, device=device, logo_exclusions=logo_exclusions
        )
        return bulls, persons, used_device

    def detect_with_fallbacks(
        self,
        frame: np.ndarray,
        conf: float,
        imgsz: int,
        device: str,
        logo_exclusions: Optional[List[PolygonRegion]] = None,
    ) -> Tuple[List[ObjectDetection], List[ObjectDetection], List[ObjectDetection], str]:
        """Return (bull_detections, person_detections, quadruped_fallbacks, actual_device_used)."""
        if self.model is None:
            return [], [], [], device

        target_classes = sorted(set(self.person_ids + self.cattle_ids + self.quadruped_ids)) or None
        # Allow slightly lower proposal confidence for cattle (which are often partially occluded by tamers),
        # while filtering non-arena small boxes in BullTracker and keeping strict `conf` for persons.
        query_conf = max(0.20, conf - 0.12)
        active_model = (
            self.model_manager.get_fast_cpu_model("object", self.model_name, imgsz)
            if device == "cpu"
            else None
        ) or self.model

        bulls: List[ObjectDetection] = []
        persons: List[ObjectDetection] = []
        quadrupeds: List[ObjectDetection] = []
        h, w = frame.shape[:2]
        frame_area = float(max(1, h * w))
        names: Dict[int, str] = getattr(self.model, "names", {}) or {}

        if getattr(active_model, "is_ort_detect", False):
            raw_boxes = active_model.predict_boxes(frame, conf=query_conf, classes=target_classes)
            used_device = "cpu"
            det_iter = raw_boxes
        else:
            results, used_device = self.model_manager.predict_with_oom_fallback(
                active_model, frame, conf=query_conf, imgsz=imgsz, device=device, classes=target_classes
            )
            if not results or results[0].boxes is None or len(results[0].boxes) == 0:
                return bulls, persons, quadrupeds, used_device
            boxes = results[0].boxes
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            det_iter = [
                ((float(b[0]), float(b[1]), float(b[2]), float(b[3])), float(s), int(c))
                for b, s, c in zip(xyxy_arr, conf_arr, cls_arr)
            ]

        for (x1, y1, x2, y2), score, cid in det_iter:
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            if logo_exclusions and any(point_in_polygon(cx, cy, reg, w, h) for reg in logo_exclusions):
                continue

            cname = str(names.get(int(cid), str(cid)))
            area_frac = ((x2 - x1) * (y2 - y1)) / frame_area
            in_tv_logo_corner = (
                area_frac < 0.038 and cx < w * 0.30 and cy > h * 0.65
            )
            if int(cid) in self.cattle_ids:
                # Only allow occluded low-confidence cattle proposals if large enough to be an arena bull
                if float(score) >= conf or (float(score) >= 0.22 and area_frac >= 0.04):
                    bulls.append(ObjectDetection("bull", int(cid), cname, float(score), (x1, y1, x2, y2)))
            elif int(cid) in self.quadruped_ids:
                # COCO YOLOv8n frequently labels rear-view or dust-occluded Jallikattu bulls as horse/elephant.
                # Promote large, high-confidence arena horse/elephant boxes directly; keep others as continuation fallbacks.
                if (
                    cname.lower() in ("horse", "elephant")
                    and not in_tv_logo_corner
                    and float(score) >= max(0.38, conf)
                    and area_frac >= 0.035
                ):
                    bulls.append(ObjectDetection("bull", int(cid), cname, float(score), (x1, y1, x2, y2)))
                elif float(score) >= 0.25 and area_frac >= 0.03:
                    quadrupeds.append(ObjectDetection("bull", int(cid), cname, float(score), (x1, y1, x2, y2)))
            elif int(cid) in self.person_ids and float(score) >= conf:
                persons.append(ObjectDetection("person", int(cid), cname, float(score), (x1, y1, x2, y2)))

        return bulls, persons, quadrupeds, used_device
