"""Bull-specific persistent tracking with appearance Re-ID, duplicate suppression, and thumbnails."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np

from app.inference.object_detector import ObjectDetection
from app.inference.pose_detector import compute_iou
from app.tracking.track_manager import DetResults, TrackedObject, TrackManager


def _compute_appearance_hist(
    frame: np.ndarray, bbox: Tuple[float, float, float, float]
) -> Optional[np.ndarray]:
    """Compute normalized HSV histogram on the central torso of a bull bounding box."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    if bw < 16 or bh < 16:
        return None
    cx1 = max(0, x1 + int(bw * 0.18))
    cy1 = max(0, y1 + int(bh * 0.18))
    cx2 = min(w, x2 - int(bw * 0.18))
    cy2 = min(h, y2 - int(bh * 0.18))
    if cx2 <= cx1 + 8 or cy2 <= cy1 + 8:
        return None
    crop = frame[cy1:cy2, cx1:cx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


class BullTracker(TrackManager):
    """Tracks cattle/bulls with session-scoped B-0001.. IDs, Re-ID across brief gaps, and thumbnails."""

    def __init__(
        self,
        tracker_type: Literal["bytetrack", "botsort"] = "bytetrack",
        screenshots_dir: Optional[Path] = None,
        track_buffer: int = 90,
        reid_gap_seconds: float = 6.5,
    ) -> None:
        super().__init__(id_prefix="B-", tracker_type=tracker_type, track_buffer=track_buffer)
        self.screenshots_dir = screenshots_dir
        self.thumbnails: Dict[str, str] = {}
        self.best_thumb_conf: Dict[str, float] = {}
        self.appearance_hists: Dict[str, np.ndarray] = {}
        self.reid_gap_seconds = reid_gap_seconds

    @staticmethod
    def filter_cattle_detections(
        detections: List[ObjectDetection], frame_width: int, frame_height: int
    ) -> List[ObjectDetection]:
        """Suppress overlapping duplicate cattle boxes and tiny broadcast corner graphics."""
        if not detections:
            return []
        frame_area = float(max(1, frame_width * frame_height))
        candidates: List[ObjectDetection] = []
        for det in sorted(detections, key=lambda d: d.conf, reverse=True):
            x1, y1, x2, y2 = det.bbox
            area_frac = ((x2 - x1) * (y2 - y1)) / frame_area
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            # Filter tiny artifacts anywhere or broadcast ticker icons in lower-left corner
            if area_frac < 0.010:
                continue
            if area_frac < 0.038 and cx < frame_width * 0.30 and cy > frame_height * 0.65:
                continue

            # Deduplicate overlapping boxes for the same physical animal
            if any(compute_iou(det.bbox, kept.bbox) > 0.35 for kept in candidates):
                continue
            candidates.append(det)
        return candidates

    def _find_reid_match(
        self,
        bbox: Tuple[float, float, float, float],
        hist: Optional[np.ndarray],
        timestamp_seconds: float,
        active_ids_in_frame: set[str],
    ) -> Optional[str]:
        """Re-link a newly minted tracker ID to an inactive bull within reid_gap_seconds."""
        best_id: Optional[str] = None
        best_score = 0.0
        for sid, existing in self.registry.items():
            if sid in active_ids_in_frame:
                continue
            gap = timestamp_seconds - existing.last_seen_seconds
            if gap < 0.0 or gap > self.reid_gap_seconds:
                continue
            prev_hist = self.appearance_hists.get(sid)
            if hist is not None and prev_hist is not None:
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                if corr >= 0.42 and corr > best_score:
                    best_score = corr
                    best_id = sid
            elif len(self.registry) == 1:
                best_id = sid
                break
        return best_id

    def update_bulls(
        self,
        detections: List[ObjectDetection],
        frame: np.ndarray,
        frame_index: int,
        timestamp_seconds: float,
    ) -> List[TrackedObject]:
        h, w = frame.shape[:2]
        cleaned = self.filter_cattle_detections(detections, w, h)

        if not cleaned:
            empty = DetResults([], [], [])
            self._tracker.update(empty, frame)
            return []

        xyxy = [list(d.bbox) for d in cleaned]
        confs = [d.conf for d in cleaned]
        clss = [d.class_id for d in cleaned]
        det_batch = DetResults(xyxy, confs, clss)

        tracked_arr = self._tracker.update(det_batch, frame)
        if tracked_arr is None or len(tracked_arr) == 0:
            return []

        # Collect already-known IDs active in this frame first so Re-ID never steals an active ID
        active_ids_in_frame: set[str] = set()
        rows = []
        for row in tracked_arr:
            raw_tid = int(row[4])
            scoped_key = self._epoch_offset + raw_tid
            if scoped_key in self._raw_to_session_id:
                active_ids_in_frame.add(self._raw_to_session_id[scoped_key])
            rows.append(row)

        active: List[TrackedObject] = []
        for row in rows:
            x1, y1, x2, y2, raw_tid, score = (
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                int(row[4]),
                float(row[5]),
            )
            bbox = (x1, y1, x2, y2)
            scoped_key = self._epoch_offset + raw_tid
            hist = _compute_appearance_hist(frame, bbox)

            if scoped_key not in self._raw_to_session_id:
                reid_sid = self._find_reid_match(
                    bbox, hist, timestamp_seconds, active_ids_in_frame
                )
                if reid_sid is not None:
                    self._raw_to_session_id[scoped_key] = reid_sid
                    obj = self.registry[reid_sid]
                    obj.bbox = bbox
                    obj.conf = score
                    obj.last_seen_seconds = timestamp_seconds
                    obj.last_seen_frame = frame_index
                    obj.total_frames_seen += 1
                    obj.conf_sum += score
                    active_ids_in_frame.add(reid_sid)
                else:
                    new_sid = self._allocate_id()
                    dup_of = self._check_possible_duplicate(bbox, timestamp_seconds, w)
                    self._raw_to_session_id[scoped_key] = new_sid
                    obj = TrackedObject(
                        session_scoped_id=new_sid,
                        raw_track_id=raw_tid,
                        bbox=bbox,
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
                    active_ids_in_frame.add(new_sid)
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
                obj.bbox = bbox
                obj.conf = score
                obj.last_seen_seconds = timestamp_seconds
                obj.last_seen_frame = frame_index
                obj.total_frames_seen += 1
                obj.conf_sum += score

            if hist is not None:
                self.appearance_hists[obj.session_scoped_id] = hist

            active.append(obj)

        if self.screenshots_dir is not None:
            for obj in active:
                prev_best = self.best_thumb_conf.get(obj.session_scoped_id, -1.0)
                if obj.conf > prev_best + 0.05 or obj.session_scoped_id not in self.thumbnails:
                    x1, y1, x2, y2 = [int(v) for v in obj.bbox]
                    pad_x = max(8, int((x2 - x1) * 0.1))
                    pad_y = max(8, int((y2 - y1) * 0.1))
                    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                    cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
                    if cx2 > cx1 + 10 and cy2 > cy1 + 10:
                        crop = frame[cy1:cy2, cx1:cx2]
                        out_path = self.screenshots_dir / f"bull_{obj.session_scoped_id}.jpg"
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
                        self.thumbnails[obj.session_scoped_id] = str(out_path)
                        self.best_thumb_conf[obj.session_scoped_id] = obj.conf
        return active
