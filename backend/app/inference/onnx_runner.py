"""Lightweight direct ONNXRuntime CPU runners for YOLOv8 detection and pose models."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


COCO_OBJECT_NAMES: Dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
}


def create_ort_session(
    onnx_path: Path,
    prefer_gpu: bool = True,
    intra_threads: Optional[int] = None,
):
    """Create a tuned ONNXRuntime session using CUDAExecutionProvider when available, else CPU."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.log_severity_level = 3
    n_cpu = os.cpu_count() or 4
    so.intra_op_num_threads = (
        int(intra_threads) if intra_threads is not None else min(4, max(2, n_cpu // 2))
    )
    so.inter_op_num_threads = 1

    available = ort.get_available_providers()
    if prefer_gpu and "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)


def create_cpu_ort_session(onnx_path: Path):
    """Create a tuned CPUExecutionProvider ONNXRuntime session."""
    return create_ort_session(onnx_path, prefer_gpu=False, intra_threads=min(2, os.cpu_count() or 2))


def letterbox_bgr(frame: np.ndarray, imgsz: int) -> Tuple[np.ndarray, float, int, int]:
    """Resize and pad BGR frame identically to Ultralytics YOLO preprocessing."""
    h, w = frame.shape[:2]
    scale = min(float(imgsz) / float(max(1, w)), float(imgsz) / float(max(1, h)))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    dw, dh = (float(imgsz) - nw) / 2.0, (float(imgsz) - nh) / 2.0
    pad_w = int(round(dw - 0.1))
    pad_h = int(round(dh - 0.1))

    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized
    blob = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return blob, scale, pad_w, pad_h


class ORTYoloDetectModel:
    """Direct ONNXRuntime inference for YOLOv8 detection (eliminates Ultralytics Python overhead)."""

    def __init__(self, onnx_path: Path, imgsz: int = 320, names: Optional[Dict[int, str]] = None) -> None:
        self.onnx_path = onnx_path
        self.imgsz = int(imgsz)
        self.names: Dict[int, str] = names or dict(COCO_OBJECT_NAMES)
        self.session = create_cpu_ort_session(onnx_path)
        self.input_name = self.session.get_inputs()[0].name
        self.is_ort_detect = True

    def predict_boxes(
        self,
        frame: np.ndarray,
        conf: float,
        classes: Optional[List[int]] = None,
        iou_thresh: float = 0.55,
    ) -> List[Tuple[Tuple[float, float, float, float], float, int]]:
        fh, fw = frame.shape[:2]
        blob, scale, pad_w, pad_h = letterbox_bgr(frame, self.imgsz)
        raw = self.session.run(None, {self.input_name: blob})[0]
        preds = raw[0].T  # (N, 4 + num_classes)
        class_scores = preds[:, 4:]

        if classes:
            valid_cids = [c for c in classes if 0 <= c < class_scores.shape[1]]
            if not valid_cids:
                return []
            sub_scores = class_scores[:, valid_cids]
            sub_max = sub_scores.max(axis=1)
            mask = sub_max >= conf
            if not mask.any():
                return []
            f_preds = preds[mask]
            f_sub = sub_scores[mask]
            sub_arg = f_sub.argmax(axis=1)
            f_scores = f_sub[np.arange(len(f_preds)), sub_arg]
            f_cls = np.array([valid_cids[i] for i in sub_arg], dtype=np.int32)
        else:
            all_max = class_scores.max(axis=1)
            mask = all_max >= conf
            if not mask.any():
                return []
            f_preds = preds[mask]
            f_scores = all_max[mask]
            f_cls = class_scores[mask].argmax(axis=1).astype(np.int32)

        cx, cy, bw, bh = f_preds[:, 0], f_preds[:, 1], f_preds[:, 2], f_preds[:, 3]
        x1 = (cx - bw * 0.5 - pad_w) / scale
        y1 = (cy - bh * 0.5 - pad_h) / scale
        w_orig = bw / scale
        h_orig = bh / scale

        out: List[Tuple[Tuple[float, float, float, float], float, int]] = []
        for cid in np.unique(f_cls):
            c_mask = f_cls == cid
            c_boxes = np.stack([x1[c_mask], y1[c_mask], w_orig[c_mask], h_orig[c_mask]], axis=1).tolist()
            c_scores = f_scores[c_mask].tolist()
            idxs = cv2.dnn.NMSBoxes(c_boxes, c_scores, float(conf), float(iou_thresh))
            if len(idxs) == 0:
                continue
            for idx in np.array(idxs).flatten():
                bx, by, bwidth, bheight = c_boxes[int(idx)]
                ox1 = max(0.0, min(float(fw), bx))
                oy1 = max(0.0, min(float(fh), by))
                ox2 = max(ox1, min(float(fw), bx + bwidth))
                oy2 = max(oy1, min(float(fh), by + bheight))
                out.append(((ox1, oy1, ox2, oy2), float(c_scores[int(idx)]), int(cid)))
        return out


class ORTYoloPoseModel:
    """Direct ONNXRuntime inference for YOLOv8-Pose (17 COCO keypoints)."""

    def __init__(self, onnx_path: Path, imgsz: int = 320) -> None:
        self.onnx_path = onnx_path
        self.imgsz = int(imgsz)
        self.session = create_cpu_ort_session(onnx_path)
        self.input_name = self.session.get_inputs()[0].name
        self.is_ort_pose = True

    def predict_poses(
        self,
        frame: np.ndarray,
        conf: float = 0.30,
        iou_thresh: float = 0.55,
    ) -> List[Tuple[Tuple[float, float, float, float], float, np.ndarray]]:
        fh, fw = frame.shape[:2]
        blob, scale, pad_w, pad_h = letterbox_bgr(frame, self.imgsz)
        raw = self.session.run(None, {self.input_name: blob})[0]
        preds = raw[0].T  # (N, 56)
        scores = preds[:, 4]
        mask = scores >= conf
        if not mask.any():
            return []

        f_preds = preds[mask]
        f_scores = scores[mask]
        cx, cy, bw, bh = f_preds[:, 0], f_preds[:, 1], f_preds[:, 2], f_preds[:, 3]
        x1 = (cx - bw * 0.5 - pad_w) / scale
        y1 = (cy - bh * 0.5 - pad_h) / scale
        w_orig = bw / scale
        h_orig = bh / scale

        boxes_xywh = np.stack([x1, y1, w_orig, h_orig], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(boxes_xywh, f_scores.tolist(), float(conf), float(iou_thresh))
        if len(idxs) == 0:
            return []

        out: List[Tuple[Tuple[float, float, float, float], float, np.ndarray]] = []
        for idx in np.array(idxs).flatten():
            i = int(idx)
            bx, by, bwidth, bheight = boxes_xywh[i]
            ox1 = max(0.0, min(float(fw), bx))
            oy1 = max(0.0, min(float(fh), by))
            ox2 = max(ox1, min(float(fw), bx + bwidth))
            oy2 = max(oy1, min(float(fh), by + bheight))

            kpts = f_preds[i, 5:56].reshape(17, 3).copy()
            kpts[:, 0] = (kpts[:, 0] - pad_w) / scale
            kpts[:, 1] = (kpts[:, 1] - pad_h) / scale
            out.append(((ox1, oy1, ox2, oy2), float(f_scores[i]), kpts))
        return out
