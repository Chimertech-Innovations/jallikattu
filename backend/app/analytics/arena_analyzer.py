"""Arena boundary, directional line-crossing, and optional planar calibration analyzer."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from app.schemas.models import ArenaConfiguration, LineRegion


def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> bool:
    """Check if line segment p1->p2 intersects segment q1->q2."""
    d1 = _ccw(q1[0], q1[1], q2[0], q2[1], p1[0], p1[1])
    d2 = _ccw(q1[0], q1[1], q2[0], q2[1], p2[0], p2[1])
    d3 = _ccw(p1[0], p1[1], p2[0], p2[1], q1[0], q1[1])
    d4 = _ccw(p1[0], p1[1], p2[0], p2[1], q2[0], q2[1])

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    return False


def _matches_direction(
    prev_pt: Tuple[float, float],
    curr_pt: Tuple[float, float],
    direction: str,
) -> bool:
    dx = curr_pt[0] - prev_pt[0]
    dy = curr_pt[1] - prev_pt[1]
    if direction == "left_to_right":
        return dx > 0
    if direction == "right_to_left":
        return dx < 0
    if direction == "top_to_bottom":
        return dy > 0
    if direction == "bottom_to_top":
        return dy < 0
    return True


class ArenaAnalyzer:
    """Tracks directional bull entry/exit line crossings and planar distance calibration."""

    def __init__(self, arena: ArenaConfiguration, frame_width: int, frame_height: int) -> None:
        self.arena = arena
        self.frame_width = frame_width
        self.frame_height = frame_height
        self._prev_centroids: Dict[str, Tuple[float, float]] = {}
        self.bull_entry_timestamps: Dict[str, float] = {}
        self.bull_exit_timestamps: Dict[str, float] = {}
        self.entry_timeline: List[Dict] = []
        self.exit_timeline: List[Dict] = []

        self.pixels_per_meter: Optional[float] = self._compute_pixels_per_meter()

    def _compute_pixels_per_meter(self) -> Optional[float]:
        cal = self.arena.calibration
        if not cal.enabled or not cal.point_a or not cal.point_b or not cal.real_distance_meters:
            return None
        ax, ay = cal.point_a.x * self.frame_width, cal.point_a.y * self.frame_height
        bx, by = cal.point_b.x * self.frame_width, cal.point_b.y * self.frame_height
        px_dist = math.hypot(bx - ax, by - ay)
        if px_dist <= 1.0 or cal.real_distance_meters <= 0.0:
            return None
        return round(px_dist / cal.real_distance_meters, 4)

    def pixels_to_meters(self, distance_pixels: float) -> Optional[float]:
        if self.pixels_per_meter is None or self.pixels_per_meter <= 0.0:
            return None
        return round(distance_pixels / self.pixels_per_meter, 3)

    def _check_line_crossing(
        self,
        line: Optional[LineRegion],
        prev_pt: Tuple[float, float],
        curr_pt: Tuple[float, float],
    ) -> bool:
        if line is None or not line.enabled:
            return False
        q1 = (line.start.x * self.frame_width, line.start.y * self.frame_height)
        q2 = (line.end.x * self.frame_width, line.end.y * self.frame_height)
        if not segments_intersect(prev_pt, curr_pt, q1, q2):
            return False
        return _matches_direction(prev_pt, curr_pt, line.direction)

    def update_bull_positions(
        self, bulls: List[Dict], timestamp_seconds: float
    ) -> None:
        for bull in bulls:
            bid = bull["bull_id"]
            x1, y1, x2, y2 = bull["bbox"]
            centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            prev = self._prev_centroids.get(bid)
            if prev is not None:
                if (
                    bid not in self.bull_entry_timestamps
                    and self._check_line_crossing(self.arena.entry_line, prev, centroid)
                ):
                    ts = round(timestamp_seconds, 3)
                    self.bull_entry_timestamps[bid] = ts
                    self.entry_timeline.append({"bull_id": bid, "timestamp_seconds": ts})

                if (
                    bid not in self.bull_exit_timestamps
                    and self._check_line_crossing(self.arena.exit_line, prev, centroid)
                ):
                    ts = round(timestamp_seconds, 3)
                    self.bull_exit_timestamps[bid] = ts
                    self.exit_timeline.append({"bull_id": bid, "timestamp_seconds": ts})

            self._prev_centroids[bid] = centroid

    def reset_centroids(self) -> None:
        """Clear previous-frame centroids after a hard shot cut to prevent spurious crossings."""
        self._prev_centroids.clear()
