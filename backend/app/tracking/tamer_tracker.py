"""Arena tamer tracking with spectator exclusion and arena ROI filtering."""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

from app.inference.object_detector import ObjectDetection, point_in_polygon
from app.schemas.models import ArenaConfiguration

from app.tracking.track_manager import DetResults, TrackedObject, TrackManager


class TamerTracker(TrackManager):
    """Tracks visible arena participants (T-0001..), ignoring spectators outside arena regions."""

    def __init__(
        self,
        tracker_type: Literal["bytetrack", "botsort"] = "bytetrack",
        track_buffer: int = 45,
    ) -> None:
        super().__init__(id_prefix="T-", tracker_type=tracker_type, track_buffer=track_buffer)

    @staticmethod
    def filter_arena_participants(
        person_detections: List[ObjectDetection],
        arena: ArenaConfiguration,
        frame_width: int,
        frame_height: int,
    ) -> List[ObjectDetection]:
        """Keep only persons inside enabled arena ROI and outside enabled spectator exclusions."""
        filtered: List[ObjectDetection] = []
        has_roi = bool(
            arena.arena_roi and arena.arena_roi.enabled and len(arena.arena_roi.points) >= 3
        )
        for det in person_detections:
            cx = (det.bbox[0] + det.bbox[2]) / 2.0
            # Foot/lower-center point is more accurate for arena boundary membership
            foot_y = det.bbox[3] - 0.1 * (det.bbox[3] - det.bbox[1])

            if has_roi and arena.arena_roi is not None:
                in_roi = point_in_polygon(cx, foot_y, arena.arena_roi, frame_width, frame_height)
                if not in_roi:
                    continue

            excluded = any(
                point_in_polygon(cx, foot_y, region, frame_width, frame_height)
                for region in arena.spectator_exclusions
                if region.enabled and len(region.points) >= 3
            )
            if excluded:
                continue

            filtered.append(det)
        return filtered

    def _find_occlusion_reid_match(
        self,
        bbox: Tuple[float, float, float, float],
        timestamp_seconds: float,
        frame_w: int,
        active_ids_in_frame: set[str],
        max_gap: float = 1.5,
        tight_dist_cap: Optional[float] = None,
    ) -> Optional[str]:
        """Re-link a briefly occluded clinging tamer within 1.5s to preserve continuous hold intervals."""
        nx = (bbox[0] + bbox[2]) / 2.0
        ny = (bbox[1] + bbox[3]) / 2.0
        n_area = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
        best_id: Optional[str] = None
        best_dist = float("inf")
        for sid, existing in self.registry.items():
            if sid in active_ids_in_frame:
                continue
            gap = timestamp_seconds - existing.last_seen_seconds
            if gap <= 0.0 or gap > max_gap:
                continue
            # Allow larger pixel shift on consecutive frames (<=0.45s) during fast camera pans
            max_dist = (
                max(140.0, frame_w * 0.22)
                if gap <= 0.45
                else max(90.0, frame_w * 0.14)
            )
            if tight_dist_cap is not None:
                max_dist = min(max_dist, tight_dist_cap)
            e_area = max(1.0, (existing.bbox[2] - existing.bbox[0]) * (existing.bbox[3] - existing.bbox[1]))
            if not (0.35 <= (n_area / e_area) <= 2.8):
                continue
            ex = (existing.bbox[0] + existing.bbox[2]) / 2.0
            ey = (existing.bbox[1] + existing.bbox[3]) / 2.0
            d = math.hypot(nx - ex, ny - ey)
            # Strongly prefer tracks from the immediately preceding frame over stale lost tracks
            effective_dist = d + gap * 120.0
            if d <= max_dist and effective_dist < best_dist:
                best_dist = effective_dist
                best_id = sid
        return best_id

    def update_tamers(
        self,
        person_detections: List[ObjectDetection],
        arena: ArenaConfiguration,
        frame: np.ndarray,
        frame_index: int,
        timestamp_seconds: float,
    ) -> List[TrackedObject]:
        h, w = frame.shape[:2]
        participants = self.filter_arena_participants(person_detections, arena, w, h)
        if not participants:
            self._tracker.update(DetResults([], [], []), frame)
            return []

        det_batch = DetResults(
            [list(d.bbox) for d in participants],
            [d.conf for d in participants],
            [d.class_id for d in participants],
        )
        tracked_arr = self._tracker.update(det_batch, frame)
        if tracked_arr is None:
            tracked_arr = []

        active_ids_in_frame: set[str] = set()
        rows = []
        for row in tracked_arr:
            scoped_key = self._epoch_offset + int(row[4])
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
            if scoped_key not in self._raw_to_session_id:
                reid_sid = self._find_occlusion_reid_match(
                    bbox, timestamp_seconds, w, active_ids_in_frame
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
                    active.append(obj)
                    continue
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
                # Guard against stale lost ByteTrack tracks (>1.0s old) drifting across the frame
                # and hijacking a newly-entered/rescued tamer seen at this exact spot last frame.
                if (timestamp_seconds - obj.last_seen_seconds) > 1.0:
                    best_recent_sid: Optional[str] = None
                    best_recent_iou = 0.30
                    b_area = max(1.0, (x2 - x1) * (y2 - y1))
                    for r_sid, r_obj in self.registry.items():
                        if r_sid in active_ids_in_frame:
                            continue
                        r_gap = timestamp_seconds - r_obj.last_seen_seconds
                        if r_gap <= 0.0 or r_gap > 0.45:
                            continue
                        ix1, iy1 = max(x1, r_obj.bbox[0]), max(y1, r_obj.bbox[1])
                        ix2, iy2 = min(x2, r_obj.bbox[2]), min(y2, r_obj.bbox[3])
                        if ix2 > ix1 and iy2 > iy1:
                            inter = (ix2 - ix1) * (iy2 - iy1)
                            r_area = max(
                                1.0,
                                (r_obj.bbox[2] - r_obj.bbox[0]) * (r_obj.bbox[3] - r_obj.bbox[1]),
                            )
                            iou = inter / max(1.0, b_area + r_area - inter)
                            if iou >= best_recent_iou:
                                best_recent_iou = iou
                                best_recent_sid = r_sid
                    if best_recent_sid is not None:
                        active_ids_in_frame.discard(sid)
                        sid = best_recent_sid
                        self._raw_to_session_id[scoped_key] = sid
                        active_ids_in_frame.add(sid)
                        obj = self.registry[sid]
                obj.bbox = bbox
                obj.conf = score
                obj.last_seen_seconds = timestamp_seconds
                obj.last_seen_frame = frame_index
                obj.total_frames_seen += 1
                obj.conf_sum += score
            active.append(obj)

        # Rescue high-confidence newly entered or sprinting tamers that ByteTrack leaves
        # unconfirmed at 3-4 FPS (when fast motion + camera pan lowers frame-to-frame IoU).
        for det in participants:
            if det.conf < 0.38:
                continue
            bx1, by1, bx2, by2 = det.bbox
            det_area = max(1.0, (bx2 - bx1) * (by2 - by1))
            covered = False
            for ex in active:
                ix1, iy1 = max(bx1, ex.bbox[0]), max(by1, ex.bbox[1])
                ix2, iy2 = min(bx2, ex.bbox[2]), min(by2, ex.bbox[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    ex_area = max(1.0, (ex.bbox[2] - ex.bbox[0]) * (ex.bbox[3] - ex.bbox[1]))
                    if inter / max(1.0, det_area + ex_area - inter) >= 0.25:
                        covered = True
                        break
            if covered:
                continue
            reid_sid = self._find_occlusion_reid_match(
                det.bbox,
                timestamp_seconds,
                w,
                active_ids_in_frame,
                max_gap=0.45,
                tight_dist_cap=120.0,
            )
            if reid_sid is not None:
                obj = self.registry[reid_sid]
                obj.bbox = det.bbox
                obj.conf = det.conf
                obj.last_seen_seconds = timestamp_seconds
                obj.last_seen_frame = frame_index
                obj.total_frames_seen += 1
                obj.conf_sum += det.conf
                active_ids_in_frame.add(reid_sid)
                active.append(obj)
            else:
                new_sid = self._allocate_id()
                obj = TrackedObject(
                    session_scoped_id=new_sid,
                    raw_track_id=-1,
                    bbox=det.bbox,
                    conf=det.conf,
                    first_seen_seconds=timestamp_seconds,
                    last_seen_seconds=timestamp_seconds,
                    last_seen_frame=frame_index,
                    total_frames_seen=1,
                    conf_sum=det.conf,
                )
                self.registry[new_sid] = obj
                active_ids_in_frame.add(new_sid)
                active.append(obj)

        return active
