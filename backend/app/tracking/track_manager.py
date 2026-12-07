"""Persistent ByteTrack / BoT-SORT tracking wrapper with session-scoped IDs and shot-change handling."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

from app.inference.object_detector import ObjectDetection


class DetResults:
    """Minimal detection container matching Ultralytics BYTETracker/BOTSORT expectations."""

    def __init__(self, xyxy: np.ndarray | list, conf: np.ndarray | list, cls: np.ndarray | list) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        if len(self.xyxy) > 0:
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            cx = self.xyxy[:, 0] + w / 2.0
            cy = self.xyxy[:, 1] + h / 2.0
            self.xywh = np.stack([cx, cy, w, h], axis=1)
        else:
            self.xywh = np.zeros((0, 4), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> "DetResults":
        return DetResults(self.xyxy[mask], self.conf[mask], self.cls[mask])


@dataclass
class TrackedObject:
    session_scoped_id: str
    raw_track_id: int
    bbox: Tuple[float, float, float, float]
    conf: float
    first_seen_seconds: float
    last_seen_seconds: float
    last_seen_frame: int
    total_frames_seen: int = 1
    conf_sum: float = 0.0
    possible_duplicate_of: Optional[str] = None
    duplicate_reason: Optional[str] = None
    extra: Dict = field(default_factory=dict)

    @property
    def avg_conf(self) -> float:
        return self.conf_sum / max(1, self.total_frames_seen)


class TrackManager:
    """Manages ByteTrack or BoT-SORT for a single entity class with stable session IDs."""

    def __init__(
        self,
        id_prefix: str,
        tracker_type: Literal["bytetrack", "botsort"] = "bytetrack",
        track_buffer: int = 45,
    ) -> None:
        self.id_prefix = id_prefix
        self.tracker_type = tracker_type
        self.track_buffer = track_buffer
        self._tracker = self._create_tracker()
        self._raw_to_session_id: Dict[int, str] = {}
        self._epoch_offset = 0
        self._next_seq = 1
        self.registry: Dict[str, TrackedObject] = {}
        self.duplicate_candidates: List[Dict] = []

    def _create_tracker(self):
        if self.tracker_type == "botsort":
            args = IterableSimpleNamespace(
                tracker_type="botsort",
                track_high_thresh=0.25,
                track_low_thresh=0.10,
                new_track_thresh=0.25,
                track_buffer=self.track_buffer,
                match_thresh=0.90,
                fuse_score=True,
                gmc_method="sparseOptFlow",
                proximity_thresh=0.50,
                appearance_thresh=0.80,
                with_reid=False,
                model="auto",
            )
            return BOTSORT(args)
        args = IterableSimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=0.25,
            track_low_thresh=0.10,
            new_track_thresh=0.25,
            track_buffer=self.track_buffer,
            match_thresh=0.90,
            fuse_score=True,
        )
        return BYTETracker(args)

    def reset_on_shot_change(self) -> None:
        """Reset Kalman/track state at a hard camera cut while keeping prior session IDs unique."""
        self._epoch_offset += 100_000
        self._raw_to_session_id.clear()
        self._tracker = self._create_tracker()

    def _allocate_id(self) -> str:
        sid = f"{self.id_prefix}{self._next_seq:04d}"
        self._next_seq += 1
        return sid

    def _check_possible_duplicate(
        self, new_bbox: Tuple[float, float, float, float], timestamp_seconds: float, frame_w: int
    ) -> Optional[str]:
        """Flag if a new track appears near where an older track disappeared within 3 seconds."""
        nx = (new_bbox[0] + new_bbox[2]) / 2.0
        ny = (new_bbox[1] + new_bbox[3]) / 2.0
        max_dist = max(40.0, frame_w * 0.12)
        for existing in self.registry.values():
            gap = timestamp_seconds - existing.last_seen_seconds
            if 0.2 <= gap <= 3.0:
                ex = (existing.bbox[0] + existing.bbox[2]) / 2.0
                ey = (existing.bbox[1] + existing.bbox[3]) / 2.0
                dist = math.hypot(nx - ex, ny - ey)
                if dist <= max_dist:
                    return existing.session_scoped_id
        return None

    def update(
        self,
        detections: List[ObjectDetection],
        frame: np.ndarray,
        frame_index: int,
        timestamp_seconds: float,
    ) -> List[TrackedObject]:
        if not detections:
            empty = DetResults([], [], [])
            self._tracker.update(empty, frame)
            return []

        xyxy = [list(d.bbox) for d in detections]
        confs = [d.conf for d in detections]
        clss = [d.class_id for d in detections]
        det_batch = DetResults(xyxy, confs, clss)

        tracked_arr = self._tracker.update(det_batch, frame)
        active: List[TrackedObject] = []
        frame_w = frame.shape[1]

        if tracked_arr is None or len(tracked_arr) == 0:
            return active

        for row in tracked_arr:
            x1, y1, x2, y2, raw_tid, score = (
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                int(row[4]),
                float(row[5]),
            )
            scoped_key = self._epoch_offset + raw_tid
            if scoped_key not in self._raw_to_session_id:
                new_sid = self._allocate_id()
                dup_of = self._check_possible_duplicate((x1, y1, x2, y2), timestamp_seconds, frame_w)
                self._raw_to_session_id[scoped_key] = new_sid
                obj = TrackedObject(
                    session_scoped_id=new_sid,
                    raw_track_id=raw_tid,
                    bbox=(x1, y1, x2, y2),
                    conf=score,
                    first_seen_seconds=timestamp_seconds,
                    last_seen_seconds=timestamp_seconds,
                    last_seen_frame=frame_index,
                    total_frames_seen=1,
                    conf_sum=score,
                    possible_duplicate_of=dup_of,
                    duplicate_reason=(
                        f"Appeared within 3s near recently lost {dup_of}" if dup_of else None
                    ),
                )
                self.registry[new_sid] = obj
                if dup_of:
                    self.duplicate_candidates.append(
                        {
                            "track_id": new_sid,
                            "possible_duplicate_of": dup_of,
                            "timestamp_seconds": round(timestamp_seconds, 2),
                            "reason": obj.duplicate_reason,
                        }
                    )
            else:
                sid = self._raw_to_session_id[scoped_key]
                obj = self.registry[sid]
                obj.bbox = (x1, y1, x2, y2)
                obj.conf = score
                obj.last_seen_seconds = timestamp_seconds
                obj.last_seen_frame = frame_index
                obj.total_frames_seen += 1
                obj.conf_sum += score

            active.append(obj)

        return active
