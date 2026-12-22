"""RTMDet-Nano + RTMPose-M ONNX inference wrapper preserving exact handover preprocessing & SimCC decoding."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.inference.onnx_runner import create_ort_session
from app.utils.logging_utils import logger

# Exact constants from RTMPose_ONNX_Handover/inference/inference.py
DET_SIZE = 320
DET_CONF = 0.25
DET_NMS = 0.50

POSE_W, POSE_H = 192, 256
POSE_PADDING = 1.25
SIMCC_SPLIT = 2.0
KPT_THRESHOLD = 0.30

MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)

DET_MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float32)
DET_STD = np.array([57.375, 57.12, 58.395], dtype=np.float32)


class ORTRTMPoseModel:
    """
    Two-stage ONNX Runtime human detection (RTMDet-Nano) + pose estimation (RTMPose-M).
    Preserves original handover preprocessing, normalization, thresholds, and SimCC decoding,
    with batched RTMPose-M execution and GPU/CPU acceleration.
    """

    def __init__(self, handover_dir: Path, prefer_gpu: bool = True) -> None:
        self.handover_dir = Path(handover_dir)
        self.det_path = self.handover_dir / "models" / "rtmdet_nano_person.onnx"
        self.pose_path = self.handover_dir / "models" / "rtmpose_m.onnx"
        if not self.det_path.exists() or not self.pose_path.exists():
            raise FileNotFoundError(
                f"RTMDet/RTMPose ONNX files not found under {self.handover_dir / 'models'}"
            )

        self._lock = threading.RLock()
        self.det_session = create_ort_session(self.det_path, prefer_gpu=prefer_gpu)
        self.pose_session = create_ort_session(self.pose_path, prefer_gpu=prefer_gpu)
        self.det_input_name = self.det_session.get_inputs()[0].name
        self.pose_input_name = self.pose_session.get_inputs()[0].name

        self.is_ort_pose = True
        self.is_rtmpose = True
        self.default_kpt_threshold = KPT_THRESHOLD
        self.names: Dict[int, str] = {0: "person"}
        self.active_provider: str = (self.pose_session.get_providers() or ["CPUExecutionProvider"])[0]
        self.last_det_ms: float = 0.0
        self.last_pose_ms: float = 0.0

        logger.info(
            "Loaded RTMDet-Nano + RTMPose-M ONNX from %s (provider=%s)",
            self.handover_dir,
            self.active_provider,
        )

    def detect_people(
        self, image_bgr: np.ndarray, conf: Optional[float] = None
    ) -> List[Tuple[Tuple[float, float, float, float], float]]:
        """Run RTMDet-Nano person detector with exact handover letterbox & normalization."""
        t0 = time.perf_counter()
        det_conf = DET_CONF if conf is None else float(conf)
        h, w = image_bgr.shape[:2]
        scale = min(DET_SIZE / float(max(1, w)), DET_SIZE / float(max(1, h)))
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))

        resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((DET_SIZE, DET_SIZE, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = resized

        tensor = (canvas.astype(np.float32) - DET_MEAN) / DET_STD
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None], dtype=np.float32)

        with self._lock:
            dets, labels = self.det_session.run(None, {self.det_input_name: tensor})

        boxes_xywh: List[List[float]] = []
        scores: List[float] = []
        for row, label in zip(dets[0], labels[0]):
            if int(label) != 0 or float(row[4]) < det_conf:
                continue
            x1, y1, x2, y2, score = map(float, row[:5])
            x1 = float(np.clip(x1, 0, nw) / scale)
            x2 = float(np.clip(x2, 0, nw) / scale)
            y1 = float(np.clip(y1, 0, nh) / scale)
            y2 = float(np.clip(y2, 0, nh) / scale)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(score)

        self.last_det_ms = (time.perf_counter() - t0) * 1000.0
        if not boxes_xywh:
            return []

        indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, det_conf, DET_NMS)
        if len(indices) == 0:
            return []

        results: List[Tuple[Tuple[float, float, float, float], float]] = []
        for idx in np.asarray(indices).reshape(-1):
            x, y, bw, bh = boxes_xywh[int(idx)]
            results.append(
                (
                    (
                        float(max(0.0, x)),
                        float(max(0.0, y)),
                        float(min(float(w), x + bw)),
                        float(min(float(h), y + bh)),
                    ),
                    float(scores[int(idx)]),
                )
            )
        return results

    @staticmethod
    def _make_pose_input(
        image_bgr: np.ndarray, box: Tuple[float, float, float, float]
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Exact 192x256 aspect-preserving affine warp & ImageNet RGB normalization."""
        x1, y1, x2, y2 = map(float, box)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        crop_w = max(2.0, (x2 - x1) * POSE_PADDING)
        crop_h = max(2.0, (y2 - y1) * POSE_PADDING)

        target_ratio = POSE_W / float(POSE_H)
        if crop_w / crop_h > target_ratio:
            crop_h = crop_w / target_ratio
        else:
            crop_w = crop_h * target_ratio

        left = cx - crop_w / 2.0
        top = cy - crop_h / 2.0

        matrix = np.array(
            [
                [POSE_W / crop_w, 0.0, -left * POSE_W / crop_w],
                [0.0, POSE_H / crop_h, -top * POSE_H / crop_h],
            ],
            dtype=np.float32,
        )
        warped = cv2.warpAffine(
            image_bgr,
            matrix,
            (POSE_W, POSE_H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
        tensor = (rgb.astype(np.float32) - MEAN) / STD
        tensor = tensor.transpose(2, 0, 1).astype(np.float32)
        return tensor, {"left": left, "top": top, "crop_w": crop_w, "crop_h": crop_h}

    @staticmethod
    def _decode_simcc_batch(
        simcc_x: np.ndarray,
        simcc_y: np.ndarray,
        transforms: Sequence[Dict[str, float]],
    ) -> List[np.ndarray]:
        """Decode batched SimCC outputs into (17, 3) [x, y, score] arrays per person."""
        x_idx = np.argmax(simcc_x, axis=2)
        y_idx = np.argmax(simcc_y, axis=2)
        x_score = np.take_along_axis(simcc_x, x_idx[:, :, None], axis=2).squeeze(-1)
        y_score = np.take_along_axis(simcc_y, y_idx[:, :, None], axis=2).squeeze(-1)
        scores = np.minimum(x_score, y_score)

        out: List[np.ndarray] = []
        for i, tf in enumerate(transforms):
            x_in = x_idx[i].astype(np.float32) / SIMCC_SPLIT
            y_in = y_idx[i].astype(np.float32) / SIMCC_SPLIT
            x_frame = x_in / float(POSE_W) * tf["crop_w"] + tf["left"]
            y_frame = y_in / float(POSE_H) * tf["crop_h"] + tf["top"]
            kpts = np.stack([x_frame, y_frame, scores[i].astype(np.float32)], axis=1)
            out.append(kpts)
        return out

    def predict_poses_for_boxes(
        self,
        image_bgr: np.ndarray,
        boxes_with_scores: Sequence[Tuple[Tuple[float, float, float, float], float]],
    ) -> List[Tuple[Tuple[float, float, float, float], float, np.ndarray]]:
        """Run batched RTMPose-M on pre-detected person boxes."""
        t0 = time.perf_counter()
        valid_items = [
            (box, float(sc))
            for box, sc in boxes_with_scores
            if box[2] > box[0] + 1.0 and box[3] > box[1] + 1.0
        ]
        if not valid_items:
            self.last_pose_ms = 0.0
            return []

        tensors: List[np.ndarray] = []
        transforms: List[Dict[str, float]] = []
        for box, _ in valid_items:
            t_arr, tf = self._make_pose_input(image_bgr, box)
            tensors.append(t_arr)
            transforms.append(tf)

        batch = np.ascontiguousarray(np.stack(tensors, axis=0), dtype=np.float32)
        with self._lock:
            simcc_x, simcc_y = self.pose_session.run(None, {self.pose_input_name: batch})

        kpts_list = self._decode_simcc_batch(simcc_x, simcc_y, transforms)
        self.last_pose_ms = (time.perf_counter() - t0) * 1000.0
        return [
            (box, sc, kpts)
            for (box, sc), kpts in zip(valid_items, kpts_list)
        ]

    def predict_poses(
        self,
        frame: np.ndarray,
        conf: float = DET_CONF,
        iou_thresh: float = DET_NMS,  # kept for interface compatibility with ORTYoloPoseModel
        focus_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ) -> List[Tuple[Tuple[float, float, float, float], float, np.ndarray]]:
        """Full RTMDet-Nano person detection + batched RTMPose-M pose estimation.

        When focus_boxes (active/recent bull boxes) are provided, RTMPose-M runs only
        on tamers within 1.8x bull diagonal (min 280px) of a bull so distant gallery
        spectators do not waste CPU inference time, while all RTMDet person boxes are
        still returned for tracking.
        """
        del iou_thresh
        # Preserve handover DET_CONF=0.25 unless caller explicitly raises threshold above it
        people = self.detect_people(frame, conf=min(float(conf), DET_CONF))
        if not people:
            self.last_pose_ms = 0.0
            return []
        if not focus_boxes:
            return self.predict_poses_for_boxes(frame, people)

        near_people: List[Tuple[Tuple[float, float, float, float], float]] = []
        far_people: List[Tuple[Tuple[float, float, float, float], float]] = []
        for box, sc in people:
            px1, py1, px2, py2 = box
            is_near = False
            for fb in focus_boxes:
                fx1, fy1, fx2, fy2 = fb
                f_diag = float(np.hypot(fx2 - fx1, fy2 - fy1))
                margin = max(280.0, 1.8 * f_diag)
                if (
                    px2 >= fx1 - margin
                    and px1 <= fx2 + margin
                    and py2 >= fy1 - margin
                    and py1 <= fy2 + margin
                ):
                    is_near = True
                    break
            if is_near:
                near_people.append((box, sc))
            else:
                far_people.append((box, sc))

        out = self.predict_poses_for_boxes(frame, near_people) if near_people else []
        if not near_people:
            self.last_pose_ms = 0.0
        zero_kpts = np.zeros((17, 3), dtype=np.float32)
        for box, sc in far_people:
            out.append((box, float(sc), zero_kpts))
        return out
