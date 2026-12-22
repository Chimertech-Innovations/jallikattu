"""Human pose estimator using YOLOv8-Pose (17 COCO keypoints + left/right wrists)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.inference.model_manager import ModelManager


COCO_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


@dataclass
class Keypoint2D:
    index: int
    name: str
    x: float
    y: float
    conf: float
    visible: bool


@dataclass
class PoseDetection:
    bbox: Tuple[float, float, float, float]
    conf: float
    keypoints: List[Keypoint2D]

    @property
    def left_wrist(self) -> Optional[Keypoint2D]:
        if len(self.keypoints) > 9 and self.keypoints[9].visible:
            return self.keypoints[9]
        return None

    @property
    def right_wrist(self) -> Optional[Keypoint2D]:
        if len(self.keypoints) > 10 and self.keypoints[10].visible:
            return self.keypoints[10]
        return None


def compute_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


class PoseDetector:
    """Detects human skeletons and extracts visible wrists without fabricating occluded keypoints."""

    def __init__(self, model_manager: ModelManager, model_name: Optional[str] = None) -> None:
        self.model_manager = model_manager
        self.model_name = model_name
        self.model = model_manager.load_model("pose", model_name)

    @property
    def is_available(self) -> bool:
        return self.model is not None

    @property
    def last_det_ms(self) -> float:
        return float(getattr(self, "_last_det_ms", getattr(self.model, "last_det_ms", 0.0)))

    @property
    def last_pose_ms(self) -> float:
        return float(getattr(self, "_last_pose_ms", getattr(self.model, "last_pose_ms", 0.0)))

    def detect(
        self,
        frame: np.ndarray,
        conf: float,
        keypoint_conf: float,
        imgsz: int,
        device: str,
        offset_xy: Tuple[int, int] = (0, 0),
        focus_boxes: Optional[List[Tuple[float, float, float, float]]] = None,
    ) -> Tuple[List[PoseDetection], str]:
        if self.model is None:
            return [], device

        active_model = (
            self.model_manager.get_fast_cpu_model("pose", self.model_name, imgsz)
            if device == "cpu"
            else None
        ) or self.model
        poses: List[PoseDetection] = []
        ox, oy = offset_xy

        if getattr(active_model, "is_ort_pose", False):
            # Preserve RTMPose-M handover KPT_THRESHOLD=0.30 when using RTMPose-M
            is_rtmpose = bool(getattr(active_model, "is_rtmpose", False))
            eff_kpt_conf = (
                float(getattr(active_model, "default_kpt_threshold", keypoint_conf))
                if is_rtmpose
                else keypoint_conf
            )
            if is_rtmpose and focus_boxes:
                raw_poses = active_model.predict_poses(frame, conf=conf, focus_boxes=focus_boxes)
            else:
                raw_poses = active_model.predict_poses(frame, conf=conf)
            self._last_det_ms = float(getattr(active_model, "last_det_ms", 0.0))
            self._last_pose_ms = float(getattr(active_model, "last_pose_ms", 0.0))
            used_device = (
                "cuda:0"
                if "CUDA" in str(getattr(active_model, "active_provider", ""))
                else "cpu"
            )
            for bbox, score, kpts_arr in raw_poses:
                klist: List[Keypoint2D] = []
                for idx in range(17):
                    raw_x, raw_y, kc = float(kpts_arr[idx][0]), float(kpts_arr[idx][1]), float(kpts_arr[idx][2])
                    visible = kc >= eff_kpt_conf and (raw_x > 1.0 or raw_y > 1.0)
                    klist.append(
                        Keypoint2D(
                            index=idx,
                            name=COCO_KEYPOINT_NAMES[idx],
                            x=(raw_x + ox) if visible else 0.0,
                            y=(raw_y + oy) if visible else 0.0,
                            conf=round(kc, 4),
                            visible=visible,
                        )
                    )
                poses.append(
                    PoseDetection(
                        bbox=(bbox[0] + ox, bbox[1] + oy, bbox[2] + ox, bbox[3] + oy),
                        conf=float(score),
                        keypoints=klist,
                    )
                )
            return poses, used_device

        results, used_device = self.model_manager.predict_with_oom_fallback(
            active_model, frame, conf=conf, imgsz=imgsz, device=device
        )
        if not results:
            return poses, used_device

        res = results[0]
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return poses, used_device

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        boxes_conf = res.boxes.conf.cpu().numpy()
        kpts_xy = res.keypoints.xy.cpu().numpy()
        kpts_conf = (
            res.keypoints.conf.cpu().numpy()
            if res.keypoints.conf is not None
            else np.ones((len(boxes_xyxy), 17), dtype=np.float32)
        )

        for bbox, score, xy, kconf in zip(boxes_xyxy, boxes_conf, kpts_xy, kpts_conf):
            klist = []
            for idx in range(min(17, len(xy))):
                raw_x, raw_y = float(xy[idx][0]), float(xy[idx][1])
                kc = float(kconf[idx]) if idx < len(kconf) else 0.0
                # Do not treat (0, 0) or low-confidence occluded points as reliable
                visible = kc >= keypoint_conf and (raw_x > 1.0 or raw_y > 1.0)
                klist.append(
                    Keypoint2D(
                        index=idx,
                        name=COCO_KEYPOINT_NAMES[idx],
                        x=(raw_x + ox) if visible else 0.0,
                        y=(raw_y + oy) if visible else 0.0,
                        conf=round(kc, 4),
                        visible=visible,
                    )
                )
            poses.append(
                PoseDetection(
                    bbox=(
                        float(bbox[0]) + ox,
                        float(bbox[1]) + oy,
                        float(bbox[2]) + ox,
                        float(bbox[3]) + oy,
                    ),
                    conf=float(score),
                    keypoints=klist,
                )
            )
        return poses, used_device

    def detect_in_roi(
        self,
        frame: np.ndarray,
        roi_bbox: Tuple[int, int, int, int],
        conf: float,
        keypoint_conf: float,
        imgsz: int,
        device: str,
    ) -> Tuple[List[PoseDetection], str]:
        """Run pose estimation only on a cropped ROI around active bull(s) for high speed & wrist detail."""
        x1, y1, x2, y2 = roi_bbox
        if x2 <= x1 + 20 or y2 <= y1 + 20:
            return [], device
        crop = frame[y1:y2, x1:x2]
        return self.detect(
            crop,
            conf=conf,
            keypoint_conf=keypoint_conf,
            imgsz=imgsz,
            device=device,
            offset_xy=(x1, y1),
        )


def match_pose_to_bbox(
    person_bbox: Tuple[float, float, float, float], poses: List[PoseDetection], min_iou: float = 0.25
) -> Optional[PoseDetection]:
    """Associate the best matching YOLOv8-Pose skeleton to a tracked person bbox."""
    best_pose: Optional[PoseDetection] = None
    best_score = min_iou
    for pose in poses:
        iou = compute_iou(person_bbox, pose.bbox)
        if iou >= best_score:
            best_score = iou
            best_pose = pose
    return best_pose
