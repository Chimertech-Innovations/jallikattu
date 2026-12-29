"""Temporal-consistency wrist-to-bull-anatomy interaction & contact analyzer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.analytics.arena_analyzer import ArenaAnalyzer
from app.analytics.safety_analyzer import evaluate_safety_observation
from app.schemas.models import InteractionEvent


def _point_to_bbox_distance(
    px: float, py: float, bbox: Tuple[float, float, float, float]
) -> float:
    x1, y1, x2, y2 = bbox
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


def _bbox_distance(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    dx = max(ax1 - bx2, bx1 - ax2, 0.0)
    dy = max(ay1 - by2, by1 - ay2, 0.0)
    return math.hypot(dx, dy)


def _bbox_vertical_overlap_frac(
    bull_bbox: Tuple[float, float, float, float],
    tamer_bbox: Tuple[float, float, float, float],
) -> float:
    by1, by2 = bull_bbox[1], bull_bbox[3]
    ty1, ty2 = tamer_bbox[1], tamer_bbox[3]
    ov_y = max(0.0, min(by2, ty2) - max(by1, ty1))
    return ov_y / max(1.0, ty2 - ty1)


FOUL_ANATOMY_REGIONS = {"bull_horn", "bull_tail", "bull_hind_legs"}
MIN_FOUL_DURATION_SECONDS = 0.25
MIN_FOUL_WRIST_CONF = 0.35
MIN_FOUL_MOTION_LOCK_REJECT = 0.35
MIN_FOUL_MOTION_LOCK_CONFIRM = 0.52


def _is_natural_hanging_tail_overlap(
    tail_bbox: Tuple[float, float, float, float],
    bull_bbox: Tuple[float, float, float, float],
    tamer_bbox: Tuple[float, float, float, float],
    raw_wrist_dist_px: float,
) -> bool:
    """
    Detect 2D parallax false positives where a bull's tail hangs straight down naturally
    (tall narrow vertical box: width/height < 0.65) and a background runner or outstretched
    hand in the air projects near the tail edge without actually pulling/deforming it.
    """
    tx1, ty1, tx2, ty2 = tail_bbox
    tw = max(1.0, tx2 - tx1)
    th = max(1.0, ty2 - ty1)
    aspect_w_over_h = tw / th

    # If the tail is visibly stretched/bent outward (aspect >= 0.65), it is NOT hanging naturally
    if aspect_w_over_h >= 0.65:
        return False

    by1, by2 = bull_bbox[1], bull_bbox[3]
    bh = max(1.0, by2 - by1)
    tamer_y2 = tamer_bbox[3]

    # Case 1: Person's feet are clearly behind the bull in 3D depth (higher up in 2D frame)
    if tamer_y2 < by2 - 0.12 * bh:
        return True

    # Case 2: Tail hangs straight down naturally and wrist is outside the tail box (hovering in air)
    if raw_wrist_dist_px > 2.0:
        return True

    return False


def _compute_pair_motion_lock(
    samples: List[Tuple[float, Tuple[float, float], Tuple[float, float], float]],
    max_rel_speed_diag: float = 0.55,
) -> Optional[float]:
    """
    Compute temporal motion-lock (0.0 = uncorrelated pass-by, 1.0 = locked together)
    between the tamer's wrist and the bull's anatomical part across consecutive contact frames.
    """
    if len(samples) < 2:
        return None
    scores: List[float] = []
    for prev, curr in zip(samples, samples[1:]):
        dt = curr[0] - prev[0]
        if dt <= 0.01:
            continue
        dw_x = curr[1][0] - prev[1][0]
        dw_y = curr[1][1] - prev[1][1]
        dp_x = curr[2][0] - prev[2][0]
        dp_y = curr[2][1] - prev[2][1]
        rel_disp = math.hypot(dw_x - dp_x, dw_y - dp_y)
        rel_speed_diag = (rel_disp / dt) / max(1.0, curr[3])
        lock = max(0.0, 1.0 - (rel_speed_diag / max(0.05, max_rel_speed_diag)))
        scores.append(lock)
    if not scores:
        return None
    return round(sum(scores) / len(scores), 3)


def _tail_tip_box(
    tail_bbox: Tuple[float, float, float, float],
    bull_bbox: Tuple[float, float, float, float],
    wrist_x: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """
    Extend a detected bull_tail box along its outward pulling direction (toward the
    pulling hand / away from bull center) to cover thin taut tail-tip hair.
    """
    tx1, ty1, tx2, ty2 = tail_bbox
    bx1, by1, bx2, by2 = bull_bbox
    tw = max(1.0, tx2 - tx1)
    bw = max(1.0, bx2 - bx1)
    tcx = (tx1 + tx2) / 2.0
    bcx = (bx1 + bx2) / 2.0
    ext_x = min(62.0, max(tw * 0.80, bw * 0.22))
    ext_y = 14.0
    extend_right = (wrist_x >= tcx) if wrist_x is not None else (tcx >= bcx)
    if extend_right:
        return (tx1, ty1 - ext_y, tx2 + ext_x, ty2 + ext_y)
    return (tx1 - ext_x, ty1 - ext_y, tx2, ty2 + ext_y)


def _arm_reaches_toward_box(
    kpts: List[Dict[str, Any]],
    wrist_side: str,
    wx: float,
    wy: float,
    target_bbox: Tuple[float, float, float, float],
) -> bool:
    """True when the visible elbow is farther from target_bbox than the wrist (arm reaching/pulling)."""
    elbow_idx = 7 if wrist_side == "left" else (8 if wrist_side == "right" else -1)
    if elbow_idx < 0 or len(kpts) <= elbow_idx or not kpts[elbow_idx].get("visible"):
        return False
    if float(kpts[elbow_idx].get("conf", 0.0)) < 0.30:
        return False
    ex, ey = float(kpts[elbow_idx]["x"]), float(kpts[elbow_idx]["y"])
    return _point_to_bbox_distance(wx, wy, target_bbox) + 4.0 < _point_to_bbox_distance(ex, ey, target_bbox)


def _hand_grip_points(
    kpts: List[Dict[str, Any]],
    wrist_side: str,
    wx: float,
    wy: float,
) -> List[Tuple[float, float]]:
    """
    Return [wrist_point] plus a projected palm/hand point slightly past the wrist
    along the elbow->wrist forearm vector (COCO pose marks the wrist joint, not fingertips).
    """
    pts: List[Tuple[float, float]] = [(wx, wy)]
    elbow_idx = 7 if wrist_side == "left" else (8 if wrist_side == "right" else -1)
    if elbow_idx >= 0 and len(kpts) > elbow_idx and kpts[elbow_idx].get("visible"):
        econf = float(kpts[elbow_idx].get("conf", 0.0))
        if econf >= 0.30:
            ex, ey = float(kpts[elbow_idx]["x"]), float(kpts[elbow_idx]["y"])
            dx, dy = wx - ex, wy - ey
            flen = math.hypot(dx, dy)
            if flen >= 8.0:
                ext = min(24.0, flen * 0.25)
                pts.append((wx + (dx / flen) * ext, wy + (dy / flen) * ext))
    return pts


def _is_foreground_spectator(
    bull_bbox: Tuple[float, float, float, float],
    tamer_bbox: Tuple[float, float, float, float],
    frame_h: int,
    kpts: List[Dict[str, Any]],
    bull_anats: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    """
    Reject foreground spectators standing closer to the camera (bottom edge of frame)
    whose 2D bounding box overlaps the bull in depth without physically touching it.
    Preserves full-body chasing tamers running beside/behind the bull (e.g. grabbing
    a rear-view bull's tail while their feet touch the bottom of the frame).
    """
    bx1, by1, bx2, by2 = bull_bbox
    tx1, ty1, tx2, ty2 = tamer_bbox
    bh = max(1.0, by2 - by1)
    bw = max(1.0, bx2 - bx1)
    th = max(1.0, ty2 - ty1)
    tw = max(1.0, tx2 - tx1)

    # Horizontal overlap fraction of the person box over the bull box
    ov_x = max(0.0, min(bx2, tx2) - max(bx1, tx1))
    h_ov = ov_x / tw

    # A person standing beside/behind the bull (minimal horizontal overlap with bull body)
    # is a chasing tamer, not a foreground spectator standing directly in front of the bull.
    if h_ov < 0.15:
        return False

    # Check if lower-body ankles (COCO 15, 16) are visible (full-body arena tamer vs waist-up crop)
    has_visible_ankles = any(
        len(kpts) > idx and kpts[idx].get("visible") and float(kpts[idx].get("conf", 0.0)) >= 0.35
        for idx in (15, 16)
    )

    # Case 1: Waist-up / cropped spectator at the bottom edge of the camera frame standing in front of bull
    if frame_h > 0 and ty2 >= frame_h * 0.92 and ty2 > by2 + 0.12 * bh and not has_visible_ankles:
        return True

    # Case 2: Person's ground plane is far below the bull's hooves while overlapping the bull in 2D depth
    # without actively reaching wrists into the bull's upper body or gripping a stretched bull_tail
    if ty2 > by2 + 0.28 * bh and th >= 0.75 * bh and h_ov >= 0.25:
        has_active_grip = False
        for idx, side in ((9, "left"), (10, "right")):
            if len(kpts) > idx and kpts[idx].get("visible") and float(kpts[idx].get("conf", 0.0)) >= 0.45:
                wx, wy = float(kpts[idx]["x"]), float(kpts[idx]["y"])
                if bx1 + 0.12 * bw <= wx <= bx2 - 0.12 * bw and by1 <= wy <= by1 + 0.55 * bh:
                    has_active_grip = True
                    break
                if has_visible_ankles and bull_anats:
                    for anat in bull_anats:
                        if anat.get("label") == "bull_tail":
                            tip_box = _tail_tip_box(anat["bbox"], bull_bbox, wrist_x=wx)
                            if _point_to_bbox_distance(wx, wy, tip_box) <= 24.0 and _arm_reaches_toward_box(
                                kpts, side, wx, wy, anat["bbox"]
                            ):
                                has_active_grip = True
                                break
                    if has_active_grip:
                        break
        if not has_active_grip:
            return True

    return False


def _is_bystander_above_bull(
    bull_bbox: Tuple[float, float, float, float],
    tamer_bbox: Tuple[float, float, float, float],
    kpts: List[Dict[str, Any]],
    bull_anats: Optional[List[Dict[str, Any]]] = None,
    anat_thresh_px: float = 24.0,
) -> bool:
    """Detect spectators standing behind/above the bull whose lower legs graze bull_y1."""
    by1, by2 = bull_bbox[1], bull_bbox[3]
    bw = max(1.0, bull_bbox[2] - bull_bbox[0])
    bh = max(1.0, by2 - by1)
    v_ov = _bbox_vertical_overlap_frac(bull_bbox, tamer_bbox)
    if tamer_bbox[1] < by1 - 0.12 * bh and v_ov < 0.24:
        for idx in (9, 10):
            if len(kpts) > idx and kpts[idx].get("visible"):
                wy = float(kpts[idx]["y"])
                wx = float(kpts[idx]["x"])
                if bull_anats and any(
                    _point_to_bbox_distance(wx, wy, a["bbox"]) <= min(16.0, anat_thresh_px)
                    for a in bull_anats
                ):
                    return False
                if (
                    bull_bbox[0] + 0.08 * bw <= wx <= bull_bbox[2] - 0.08 * bw
                    and by1 <= wy <= by1 + 0.75 * bh
                ):
                    return False
        return True
    return False


def _is_upper_body_hump_embrace(
    bull_bbox: Tuple[float, float, float, float],
    tamer_bbox: Tuple[float, float, float, float],
    kpts: List[Dict[str, Any]],
) -> Tuple[bool, str]:
    """
    Detect a tamer deeply embracing the bull's hump/upper body even when wrists
    are occluded behind the bull's neck or pressed dark-on-dark against the coat.
    """
    bx1, by1, bx2, by2 = bull_bbox
    tx1, ty1, tx2, ty2 = tamer_bbox
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    tw = max(1.0, tx2 - tx1)
    ix1, iy1 = max(bx1, tx1), max(by1, ty1)
    ix2, iy2 = min(bx2, tx2), min(by2, ty2)
    if ix2 <= ix1 or iy2 <= iy1:
        return False, "unknown"

    inter_area = (ix2 - ix1) * (iy2 - iy1)
    area_b = bw * bh
    area_t = max(1.0, tw * (ty2 - ty1))
    min_overlap_ratio = inter_area / min(area_b, area_t)
    v_ov = (iy2 - iy1) / max(1.0, ty2 - ty1)
    h_ov = (ix2 - ix1) / tw
    icx = (ix1 + ix2) / 2.0
    icy = (iy1 + iy2) / 2.0

    # Must penetrate deep into the bull's interior body/hump (not side/corner grazing)
    if v_ov < 0.38 or h_ov < 0.50 or min_overlap_ratio < 0.28:
        return False, "unknown"
    if not (bx1 + 0.16 * bw <= icx <= bx2 - 0.16 * bw):
        return False, "unknown"
    if iy1 > by1 + 0.60 * bh or iy2 < by1 + 0.28 * bh or icy > by1 + 0.72 * bh:
        return False, "unknown"

    # Reject upright spectators behind the bull whose upper chest is well above bull_top
    if ty1 < by1 - 0.55 * bh and v_ov < 0.45:
        return False, "unknown"

    # Determine visible arm/elbow side if pose partially visible
    for side, idx in (("left", 7), ("right", 8), ("left", 5), ("right", 6)):
        if len(kpts) > idx and kpts[idx].get("visible"):
            ky = float(kpts[idx]["y"])
            kx = float(kpts[idx]["x"])
            if bx1 + 0.08 * bw <= kx <= bx2 - 0.08 * bw and by1 - 0.15 * bh <= ky <= by1 + 0.72 * bh:
                return True, side
    return True, "unknown"


@dataclass
class ActiveTrackPair:
    event_id: str
    bull_id: str
    tamer_id: str
    wrist: str
    anatomical_region: str
    event_type: str
    start_seconds: float
    last_seconds: float
    start_frame: int
    last_frame: int
    confidences: List[float] = field(default_factory=list)
    distances_px: List[float] = field(default_factory=list)
    observed_frames: int = 1
    contact_frames: int = 0
    missed_frames: int = 0
    last_contact_seconds: Optional[float] = None
    max_concurrent: int = 1
    screenshot_path: Optional[str] = None
    safety_flag: bool = False
    safety_reason: Optional[str] = None
    motion_samples: List[Tuple[float, Tuple[float, float], Tuple[float, float], float]] = field(
        default_factory=list
    )
    max_tail_aspect: float = 0.0


class InteractionAnalyzer:
    """
    Analyses observable proximity and apparent contact between tracked human wrists
    and detected bull anatomical regions using temporal consistency.
    """

    def __init__(
        self,
        session_id: str,
        screenshots_dir: Path,
        arena_analyzer: ArenaAnalyzer,
        anatomy_available: bool,
        min_sustained_frames: int = 3,
        max_gap_frames: int = 3,
        depth_estimator: Optional[Any] = None,
        grip_classifier: Optional[Any] = None,
    ) -> None:
        self.session_id = session_id
        self.screenshots_dir = screenshots_dir
        self.arena_analyzer = arena_analyzer
        self.anatomy_available = anatomy_available
        self.min_sustained_frames = min_sustained_frames
        self.max_gap_frames = max_gap_frames
        self.depth_estimator = depth_estimator
        self.grip_classifier = grip_classifier

        self._event_seq = 1
        self._active: Dict[Tuple[str, str, str, str], ActiveTrackPair] = {}
        self.completed_events: List[InteractionEvent] = []
        self.max_concurrent_observed: int = 0

    def _next_event_id(self) -> str:
        eid = f"EV-{self._event_seq:06d}"
        self._event_seq += 1
        return eid

    def _save_event_screenshot(
        self,
        event_id: str,
        frame: np.ndarray,
        bull_bbox: Tuple[float, float, float, float],
        tamer_bbox: Optional[Tuple[float, float, float, float]] = None,
        bull_id: str = "",
        tamer_id: str = "",
        wrist_point: Optional[Tuple[float, float]] = None,
        label_text: Optional[str] = None,
        anatomy_bbox: Optional[Tuple[float, float, float, float]] = None,
        anatomy_label: Optional[str] = None,
    ) -> str:
        h, w = frame.shape[:2]
        bx1, by1, bx2, by2 = [int(v) for v in bull_bbox]
        ux1, uy1, ux2, uy2 = bx1, by1, bx2, by2
        if tamer_bbox is not None:
            tx1, ty1, tx2, ty2 = [int(v) for v in tamer_bbox]
            ux1, uy1 = min(ux1, tx1), min(uy1, ty1)
            ux2, uy2 = max(ux2, tx2), max(uy2, ty2)
        pad_x = max(36, int((ux2 - ux1) * 0.18))
        pad_y = max(36, int((uy2 - uy1) * 0.18))
        cx1, cy1 = max(0, ux1 - pad_x), max(0, uy1 - pad_y)
        cx2, cy2 = min(w, ux2 + pad_x), min(h, uy2 + pad_y)
        crop = (
            frame[cy1:cy2, cx1:cx2].copy()
            if (cx2 > cx1 + 20 and cy2 > cy1 + 20)
            else frame.copy()
        )
        # Draw clean Bull (emerald) & Tamer (blue) boxes + anatomy & wrist marker on crop
        cv2.rectangle(crop, (bx1 - cx1, by1 - cy1), (bx2 - cx1, by2 - cy1), (129, 185, 16), 2)
        if bull_id:
            cv2.putText(
                crop, bull_id, (max(4, bx1 - cx1), max(18, by1 - cy1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (129, 185, 16), 2, cv2.LINE_AA
            )
        if tamer_bbox is not None:
            tx1, ty1, tx2, ty2 = [int(v) for v in tamer_bbox]
            cv2.rectangle(crop, (tx1 - cx1, ty1 - cy1), (tx2 - cx1, ty2 - cy1), (246, 130, 59), 2)
            if tamer_id:
                cv2.putText(
                    crop, tamer_id, (max(4, tx1 - cx1), max(18, ty1 - cy1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (246, 130, 59), 2, cv2.LINE_AA
                )
        if anatomy_bbox is not None:
            ax1, ay1, ax2, ay2 = [int(v) for v in anatomy_bbox]
            is_foul_part = anatomy_label in ("bull_horn", "bull_tail", "bull_hind_legs")
            acol = (68, 68, 239) if is_foul_part else (16, 185, 129)
            cv2.rectangle(crop, (ax1 - cx1, ay1 - cy1), (ax2 - cx1, ay2 - cy1), acol, 2)
            if anatomy_label:
                cv2.putText(
                    crop, anatomy_label.replace("bull_", "").upper(),
                    (max(4, ax1 - cx1), max(18, ay1 - cy1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, acol, 2, cv2.LINE_AA,
                )
        if wrist_point is not None:
            cv2.circle(
                crop,
                (int(wrist_point[0]) - cx1, int(wrist_point[1]) - cy1),
                6,
                (11, 158, 245),
                -1,
                cv2.LINE_AA,
            )
        if label_text:
            is_foul_banner = "FOUL" in label_text
            bg_col = (40, 20, 140) if is_foul_banner else (15, 23, 42)
            cv2.rectangle(crop, (0, 0), (min(crop.shape[1], 440), 26), bg_col, -1)
            cv2.putText(
                crop, label_text, (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
            )
        out = self.screenshots_dir / f"{event_id}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return str(out)

    def step(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_seconds: float,
        bulls: List[Dict[str, Any]],
        tamers: List[Dict[str, Any]],
        anatomies: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[InteractionEvent]]:
        """
        Update active interactions for this frame.
        Returns (active_overlay_items, newly_finalized_events).
        """
        # Group anatomies by bull_id
        anat_by_bull: Dict[str, List[Dict[str, Any]]] = {}
        for anat in anatomies:
            bid = anat.get("bull_id")
            if bid:
                anat_by_bull.setdefault(bid, []).append(anat)

        frame_h = int(frame.shape[0]) if frame is not None and hasattr(frame, "shape") else 0
        frame_observations: List[Dict[str, Any]] = []
        observed_keys = set()

        for bull in bulls:
            bid = bull["bull_id"]
            b_bbox = bull["bbox"]
            b_diag = math.hypot(b_bbox[2] - b_bbox[0], b_bbox[3] - b_bbox[1])
            contact_thresh_px = max(18.0, b_diag * 0.09)
            anat_thresh_px = max(12.0, b_diag * 0.028)
            foul_anat_thresh_px = max(10.0, b_diag * 0.022)
            near_thresh_px = max(45.0, b_diag * 0.25)
            bull_anats = anat_by_bull.get(bid, [])

            for tamer in tamers:
                tid = tamer["tamer_id"]
                t_bbox = tamer["bbox"]
                kpts = tamer.get("keypoints") or []

                # Spatial pre-filter: allow person near bull torso OR near any detected bull anatomy
                # (e.g. a tamer standing behind the bull pulling a long stretched tail).
                near_bull_torso = _bbox_distance(b_bbox, t_bbox) <= near_thresh_px * 1.4
                near_bull_part = any(
                    _bbox_distance(a["bbox"], t_bbox) <= max(45.0, b_diag * 0.12)
                    for a in bull_anats
                )
                if not near_bull_torso and not near_bull_part:
                    continue

                # Reject foreground spectators standing at the bottom edge / closer depth plane
                if _is_foreground_spectator(b_bbox, t_bbox, frame_h, kpts, bull_anats=bull_anats):
                    continue

                pair_already_active = any(
                    k[0] == bid
                    and k[1] == tid
                    and p.event_type in ("possible_anatomical_contact", "general_bull_contact", "sustained_apparent_contact")
                    for k, p in self._active.items()
                )
                if not pair_already_active and _is_bystander_above_bull(
                    b_bbox, t_bbox, kpts, bull_anats=bull_anats, anat_thresh_px=anat_thresh_px
                ):
                    continue

                wrists: List[Tuple[str, Optional[Dict[str, Any]]]] = []
                if len(kpts) > 9 and kpts[9].get("visible"):
                    wrists.append(("left", kpts[9]))
                if len(kpts) > 10 and kpts[10].get("visible"):
                    wrists.append(("right", kpts[10]))

                # If wrists are occluded/unavailable, distinguish upper-body hump embrace vs uncertain overlap
                if not wrists:
                    is_embrace, arm_side = _is_upper_body_hump_embrace(b_bbox, t_bbox, kpts)
                    if is_embrace and min(bull["conf"], tamer["conf"]) >= 0.35:
                        hump_match = next(
                            (
                                a
                                for a in bull_anats
                                if a["label"] == "bull_hump"
                                and _bbox_distance(t_bbox, a["bbox"]) <= anat_thresh_px
                            ),
                            None,
                        )
                        obs_region = "bull_hump" if hump_match else "general_body"
                        obs_type = "possible_anatomical_contact" if hump_match else "general_bull_contact"
                        obs = {
                            "key": (bid, tid, arm_side, obs_region),
                            "bull_id": bid,
                            "tamer_id": tid,
                            "wrist": arm_side,
                            "anatomical_region": obs_region,
                            "event_type": obs_type,
                            "conf": round((bull["conf"] + tamer["conf"]) / 2.0, 3),
                            "distance_px": 0.0,
                            "wrist_point": (
                                (t_bbox[0] + t_bbox[2]) / 2.0,
                                max(b_bbox[1], min(b_bbox[3], (t_bbox[1] + t_bbox[3]) / 2.0)),
                            ),
                            "target_point": (
                                (b_bbox[0] + b_bbox[2]) / 2.0,
                                (b_bbox[1] + b_bbox[3]) / 2.0,
                            ),
                            "bull_bbox": b_bbox,
                            "tamer_bbox": t_bbox,
                            "anatomy_bbox": hump_match["bbox"] if hump_match else None,
                        }
                        frame_observations.append(obs)
                        observed_keys.add(obs["key"])
                    else:
                        box_dist = _bbox_distance(b_bbox, t_bbox)
                        v_ov = _bbox_vertical_overlap_frac(b_bbox, t_bbox)
                        if box_dist <= contact_thresh_px * 0.5 and v_ov >= 0.25:
                            obs = {
                                "key": (bid, tid, "unknown", "general_body"),
                                "bull_id": bid,
                                "tamer_id": tid,
                                "wrist": "unknown",
                                "anatomical_region": "general_body",
                                "event_type": "uncertain_interaction",
                                "conf": round(min(bull["conf"], tamer["conf"]) * 0.7, 3),
                                "distance_px": round(box_dist, 1),
                                "wrist_point": (
                                    (t_bbox[0] + t_bbox[2]) / 2.0,
                                    (t_bbox[1] + t_bbox[3]) / 2.0,
                                ),
                                "target_point": (
                                    (b_bbox[0] + b_bbox[2]) / 2.0,
                                    (b_bbox[1] + b_bbox[3]) / 2.0,
                                ),
                                "bull_bbox": b_bbox,
                                "tamer_bbox": t_bbox,
                            }
                            frame_observations.append(obs)
                            observed_keys.add(obs["key"])
                    continue

                bw = max(1.0, b_bbox[2] - b_bbox[0])
                bh = max(1.0, b_bbox[3] - b_bbox[1])
                tw = max(1.0, t_bbox[2] - t_bbox[0])
                v_ov = _bbox_vertical_overlap_frac(b_bbox, t_bbox)
                h_ov = max(0.0, min(b_bbox[2], t_bbox[2]) - max(b_bbox[0], t_bbox[0])) / tw

                for wrist_side, wkp in wrists:
                    wx, wy = float(wkp["x"]), float(wkp["y"])
                    wconf = float(wkp["conf"])
                    key = (bid, tid, wrist_side, "bull_hump")

                    # Check detected anatomical parts first if available (Hump=Good; Horn/Tail/HindLegs=Foul)
                    grip_pts = _hand_grip_points(kpts, wrist_side, wx, wy)
                    matched_anat = None
                    best_anat_dist = float("inf")
                    for anat in bull_anats:
                        d_anat = min(
                            _point_to_bbox_distance(px, py, anat["bbox"]) for px, py in grip_pts
                        )
                        is_foul_part = anat["label"] in FOUL_ANATOMY_REGIONS
                        # Foul parts require tight wrist/palm grip inside/on bbox + solid wrist confidence.
                        # For bull_tail, also allow outward tail-tip grip when the tamer's arm is actively
                        # reaching/pulling toward the tail (covers thin taut tail-tip hair beyond RF-DETR box).
                        if is_foul_part:
                            if wconf < MIN_FOUL_WRIST_CONF:
                                continue
                            # Reject 2D parallax overlaps on a naturally hanging vertical tail
                            # (e.g. background runner or hand hovering in air beside vertical tail)
                            if anat["label"] == "bull_tail" and _is_natural_hanging_tail_overlap(
                                anat["bbox"], b_bbox, t_bbox, d_anat
                            ):
                                continue
                            if d_anat > foul_anat_thresh_px:
                                if (
                                    anat["label"] == "bull_tail"
                                    and _arm_reaches_toward_box(kpts, wrist_side, wx, wy, anat["bbox"])
                                ):
                                    tip_box = _tail_tip_box(anat["bbox"], b_bbox, wrist_x=wx)
                                    d_tip = min(
                                        _point_to_bbox_distance(px, py, tip_box) for px, py in grip_pts
                                    )
                                    if d_tip <= foul_anat_thresh_px:
                                        d_anat = d_tip
                                    else:
                                        continue
                                else:
                                    continue
                        elif d_anat > anat_thresh_px:
                            continue
                        if d_anat < best_anat_dist:
                            best_anat_dist = d_anat
                            matched_anat = anat

                    if matched_anat is not None and matched_anat["label"] in FOUL_ANATOMY_REGIONS:
                        # 3D Depth Anything V2 check: reject 2D parallax illusions where tamer & bull
                        # are in different 3D depth planes (e.g. runner behind bull).
                        if self.depth_estimator is not None and getattr(self.depth_estimator, "is_available", False):
                            same_plane, _depth_diff = self.depth_estimator.is_same_depth_plane(
                                frame, frame_index, t_bbox, b_bbox
                            )
                            if not same_plane:
                                matched_anat = None
                        # Optional trained DINOv2 5-class Grip Classifier verifier
                        if (
                            matched_anat is not None
                            and self.grip_classifier is not None
                            and getattr(self.grip_classifier, "is_available", False)
                        ):
                            grip_pred = self.grip_classifier.classify_interaction(frame, b_bbox, t_bbox)
                            if grip_pred is not None and grip_pred[0] == "No_Contact" and grip_pred[1] >= 0.70:
                                matched_anat = None

                    if matched_anat is not None:
                        region = matched_anat["label"]
                        ab = matched_anat["bbox"]
                        if region == "bull_tail":
                            # Anchor motion-lock on the gripped tail tip (nearest point on box),
                            # not the box center (which shifts as the tail stretches horizontally).
                            target_pt = (
                                max(ab[0], min(wx, ab[2])),
                                max(ab[1], min(wy, ab[3])),
                            )
                        else:
                            target_pt = ((ab[0] + ab[2]) / 2.0, (ab[1] + ab[3]) / 2.0)
                        ev_type = "possible_anatomical_contact"
                        conf = round((wconf + matched_anat["conf"] + tamer["conf"]) / 3.0, 3)
                        dist_px = best_anat_dist
                        anat_box_for_obs = ab
                    else:
                        anat_box_for_obs = None
                        d_bull = _point_to_bbox_distance(wx, wy, b_bbox)
                        gkey = (bid, tid, wrist_side, "general_body")
                        other_side = "right" if wrist_side == "left" else "left"
                        other_gkey = (bid, tid, other_side, "general_body")
                        is_continuing = (
                            (
                                gkey in self._active
                                and self._active[gkey].event_type
                                in ("general_bull_contact", "sustained_apparent_contact")
                            )
                            or (
                                other_gkey in self._active
                                and self._active[other_gkey].event_type
                                in ("general_bull_contact", "sustained_apparent_contact")
                            )
                        )
                        top_tol = (0.14 * bh) if is_continuing else (0.10 * bh)
                        side_margin = (0.02 if is_continuing else 0.05) * bw
                        bottom_frac = 0.84 if is_continuing else 0.78
                        cont_dist_ok = d_bull <= (max(14.0, b_diag * 0.035) if is_continuing else max(8.0, b_diag * 0.015))
                        cont_overlap_ok = (h_ov >= 0.22 or v_ov >= 0.22) if is_continuing else (h_ov >= 0.35 or v_ov >= 0.26)
                        wrist_in_hump_torso = (
                            cont_dist_ok
                            and b_bbox[0] + side_margin <= wx <= b_bbox[2] - side_margin
                            and b_bbox[1] - top_tol <= wy <= b_bbox[1] + bottom_frac * bh
                        )
                        if wrist_in_hump_torso and cont_overlap_ok:
                            region = "general_body"
                            target_pt = ((b_bbox[0] + b_bbox[2]) / 2.0, (b_bbox[1] + b_bbox[3]) / 2.0)
                            ev_type = "general_bull_contact"
                            conf = round((wconf + bull["conf"] + tamer["conf"]) / 3.0, 3)
                            dist_px = d_bull
                        elif d_bull <= near_thresh_px:
                            region = "general_body"
                            target_pt = ((b_bbox[0] + b_bbox[2]) / 2.0, (b_bbox[1] + b_bbox[3]) / 2.0)
                            ev_type = "person_near_bull"
                            conf = round((wconf + bull["conf"]) / 2.0, 3)
                            dist_px = d_bull
                        else:
                            continue

                    key = (bid, tid, wrist_side, region)
                    obs = {
                        "key": key,
                        "bull_id": bid,
                        "tamer_id": tid,
                        "wrist": wrist_side,
                        "anatomical_region": region,
                        "event_type": ev_type,
                        "conf": conf,
                        "distance_px": round(dist_px, 1),
                        "wrist_point": (wx, wy),
                        "target_point": target_pt,
                        "bull_bbox": b_bbox,
                        "tamer_bbox": t_bbox,
                        "anatomy_bbox": anat_box_for_obs,
                        "bull_diag": b_diag,
                    }
                    frame_observations.append(obs)
                    observed_keys.add(key)

        # Count concurrent observations per bull
        per_bull_counts: Dict[str, int] = {}
        for obs in frame_observations:
            if obs["event_type"] != "person_near_bull":
                per_bull_counts[obs["bull_id"]] = per_bull_counts.get(obs["bull_id"], 0) + 1

        total_concurrent = sum(per_bull_counts.values())
        if total_concurrent > self.max_concurrent_observed:
            self.max_concurrent_observed = total_concurrent

        # Update active state machine
        active_overlay_items: List[Dict[str, Any]] = []
        for obs in frame_observations:
            key = obs["key"]
            conc = per_bull_counts.get(obs["bull_id"], 1)
            safety_flag, safety_reason = evaluate_safety_observation(
                obs["anatomical_region"], conc, obs["event_type"]
            )

            if key not in self._active:
                eid = self._next_event_id()
                ev_t = obs["event_type"]
                is_contact = ev_t in ("possible_anatomical_contact", "general_bull_contact")
                shot_lbl = f"{obs['bull_id']} <-> {obs['tamer_id']}"
                if obs["anatomical_region"] == "bull_hump":
                    shot_lbl = f"GOOD (HUMP): {obs['bull_id']} <-> {obs['tamer_id']}"
                elif obs["anatomical_region"] in ("bull_horn", "bull_tail", "bull_hind_legs"):
                    part_tag = obs["anatomical_region"].replace("bull_", "").upper()
                    shot_lbl = f"FOUL FOUND ({part_tag}): {obs['bull_id']} <-> {obs['tamer_id']}"
                shot_path = self._save_event_screenshot(
                    eid,
                    frame,
                    obs["bull_bbox"],
                    tamer_bbox=obs.get("tamer_bbox"),
                    bull_id=obs["bull_id"],
                    tamer_id=obs["tamer_id"],
                    wrist_point=obs.get("wrist_point"),
                    label_text=shot_lbl,
                    anatomy_bbox=obs.get("anatomy_bbox"),
                    anatomy_label=obs["anatomical_region"] if obs.get("anatomy_bbox") else None,
                )
                init_motion = (
                    [
                        (
                            timestamp_seconds,
                            obs["wrist_point"],
                            obs["target_point"],
                            float(obs.get("bull_diag", 200.0)),
                        )
                    ]
                    if is_contact and obs.get("wrist_point") and obs.get("target_point")
                    else []
                )
                init_tail_aspect = 0.0
                if obs["anatomical_region"] == "bull_tail" and obs.get("anatomy_bbox") is not None:
                    ab0 = obs["anatomy_bbox"]
                    init_tail_aspect = (ab0[2] - ab0[0]) / max(1.0, ab0[3] - ab0[1])
                pair = ActiveTrackPair(
                    event_id=eid,
                    bull_id=obs["bull_id"],
                    tamer_id=obs["tamer_id"],
                    wrist=obs["wrist"],
                    anatomical_region=obs["anatomical_region"],
                    event_type=ev_t,
                    start_seconds=timestamp_seconds,
                    last_seconds=timestamp_seconds,
                    start_frame=frame_index,
                    last_frame=frame_index,
                    confidences=[obs["conf"]],
                    distances_px=[obs["distance_px"]],
                    observed_frames=1,
                    contact_frames=1 if is_contact else 0,
                    missed_frames=0,
                    last_contact_seconds=timestamp_seconds if is_contact else None,
                    max_concurrent=conc,
                    screenshot_path=shot_path,
                    safety_flag=safety_flag,
                    safety_reason=safety_reason,
                    motion_samples=init_motion,
                    max_tail_aspect=init_tail_aspect,
                )
                self._active[key] = pair
            else:
                pair = self._active[key]
                ev_t = obs["event_type"]
                is_contact = ev_t in ("possible_anatomical_contact", "general_bull_contact")
                if is_contact or pair.event_type in ("person_near_bull", "uncertain_interaction"):
                    pair.missed_frames = 0
                pair.max_concurrent = max(pair.max_concurrent, conc)
                if safety_flag:
                    pair.safety_flag = True
                    pair.safety_reason = safety_reason or pair.safety_reason

                if pair.event_type == "person_near_bull" and is_contact:
                    # Transition from walking-near to actual contact: anchor timing at contact start
                    pair.event_type = ev_t
                    pair.start_seconds = timestamp_seconds
                    pair.last_seconds = timestamp_seconds
                    pair.start_frame = frame_index
                    pair.last_frame = frame_index
                    pair.confidences = [obs["conf"]]
                    pair.distances_px = [obs["distance_px"]]
                    pair.observed_frames = 1
                    pair.contact_frames = 1
                    pair.last_contact_seconds = timestamp_seconds
                    pair.screenshot_path = self._save_event_screenshot(
                        pair.event_id,
                        frame,
                        obs["bull_bbox"],
                        tamer_bbox=obs.get("tamer_bbox"),
                        bull_id=obs["bull_id"],
                        tamer_id=obs["tamer_id"],
                        wrist_point=obs.get("wrist_point"),
                        label_text=f"{obs['bull_id']} <-> {obs['tamer_id']}",
                    )
                else:
                    if pair.event_type in ("possible_anatomical_contact", "general_bull_contact", "sustained_apparent_contact"):
                        if is_contact:
                            pair.last_seconds = timestamp_seconds
                            pair.last_frame = frame_index
                            pair.observed_frames += 1
                            pair.confidences.append(obs["conf"])
                            pair.distances_px.append(obs["distance_px"])
                            pair.contact_frames += 1
                            pair.last_contact_seconds = timestamp_seconds
                            if obs.get("wrist_point") and obs.get("target_point"):
                                pair.motion_samples.append(
                                    (
                                        timestamp_seconds,
                                        obs["wrist_point"],
                                        obs["target_point"],
                                        float(obs.get("bull_diag", 200.0)),
                                    )
                                )
                            if obs["anatomical_region"] == "bull_tail" and obs.get("anatomy_bbox") is not None:
                                ab1 = obs["anatomy_bbox"]
                                pair.max_tail_aspect = max(
                                    pair.max_tail_aspect,
                                    (ab1[2] - ab1[0]) / max(1.0, ab1[3] - ab1[1]),
                                )
                        else:
                            # Do NOT extend contact duration with non-contact frames
                            pair.missed_frames += 1
                    else:
                        pair.last_seconds = timestamp_seconds
                        pair.last_frame = frame_index
                        pair.observed_frames += 1
                        pair.confidences.append(obs["conf"])
                        pair.distances_px.append(obs["distance_px"])

                # Promote to sustained apparent contact only when actual contact persists across >= 2 frames
                if pair.event_type in ("possible_anatomical_contact", "general_bull_contact"):
                    if (
                        is_contact
                        and pair.contact_frames >= max(2, self.min_sustained_frames)
                        and pair.last_seconds > pair.start_seconds
                    ):
                        pair.event_type = "sustained_apparent_contact"
                        if pair.anatomical_region == "bull_hump":
                            hold_lbl = f"GOOD HUMP HOLD: {obs['bull_id']} <-> {obs['tamer_id']}"
                        elif pair.anatomical_region in ("bull_horn", "bull_tail", "bull_hind_legs"):
                            ptag = pair.anatomical_region.replace("bull_", "").upper()
                            hold_lbl = f"FOUL FOUND ({ptag}): {obs['bull_id']} <-> {obs['tamer_id']}"
                        else:
                            hold_lbl = f"HOLDING: {obs['bull_id']} <-> {obs['tamer_id']}"
                        pair.screenshot_path = self._save_event_screenshot(
                            pair.event_id,
                            frame,
                            obs["bull_bbox"],
                            tamer_bbox=obs.get("tamer_bbox"),
                            bull_id=obs["bull_id"],
                            tamer_id=obs["tamer_id"],
                            wrist_point=obs.get("wrist_point"),
                            label_text=hold_lbl,
                            anatomy_bbox=obs.get("anatomy_bbox"),
                            anatomy_label=obs["anatomical_region"] if obs.get("anatomy_bbox") else None,
                        )

            active_overlay_items.append(
                {
                    "event_id": self._active[key].event_id,
                    "bull_id": obs["bull_id"],
                    "tamer_id": obs["tamer_id"],
                    "wrist": obs["wrist"],
                    "anatomical_region": obs["anatomical_region"],
                    "event_type": self._active[key].event_type,
                    "confidence": obs["conf"],
                    "safety_review_flag": self._active[key].safety_flag,
                    "wrist_point": obs["wrist_point"],
                    "target_point": obs["target_point"],
                }
            )

        # Increment missed frames for un-observed active keys and finalize expired ones
        newly_finalized: List[InteractionEvent] = []
        expired_keys: List[Tuple[str, str, str, str]] = []
        for key, pair in self._active.items():
            if key not in observed_keys:
                pair.missed_frames += 1
            if pair.missed_frames > self.max_gap_frames:
                expired_keys.append(key)

        for key in expired_keys:
            pair = self._active.pop(key)
            ev = self._finalize_pair(pair)
            if ev is not None:
                self.completed_events.append(ev)
                newly_finalized.append(ev)

        return active_overlay_items, newly_finalized

    def _finalize_pair(self, pair: ActiveTrackPair) -> Optional[InteractionEvent]:
        # Ignore 1-frame transient proximity noise
        if (
            pair.event_type == "person_near_bull"
            and pair.observed_frames < 2
        ):
            return None

        dur = max(0.0, round(pair.last_seconds - pair.start_seconds, 3))

        # Foul holds (horn, tail, hind_legs) MUST be sustained across >= 2 contact frames
        # and >= 0.30s, AND pass temporal motion-lock verification so 2D depth pass-bys
        # never fire as confirmed fouls.
        motion_lock = _compute_pair_motion_lock(pair.motion_samples)
        is_borderline_foul = False
        if pair.anatomical_region in FOUL_ANATOMY_REGIONS:
            if pair.contact_frames < 2 or dur < MIN_FOUL_DURATION_SECONDS:
                return None
            # A visibly stretched/pulled horizontal tail (aspect >= 1.20) is direct geometric
            # proof of tail pulling; only apply motion-lock rejection when deformation is absent.
            tail_visibly_pulled = (
                pair.anatomical_region == "bull_tail" and pair.max_tail_aspect >= 1.20
            )
            if not tail_visibly_pulled:
                if motion_lock is not None and motion_lock < MIN_FOUL_MOTION_LOCK_REJECT:
                    return None
                if motion_lock is not None and motion_lock < MIN_FOUL_MOTION_LOCK_CONFIRM:
                    is_borderline_foul = True

        # A single frame overlap must not automatically be treated as confirmed holding;
        # mark 1-frame contact observations as uncertain_interaction for human review.
        final_type = pair.event_type
        if pair.observed_frames == 1 and final_type in (
            "possible_anatomical_contact",
            "general_bull_contact",
        ):
            final_type = "uncertain_interaction"
        avg_conf = round(sum(pair.confidences) / max(1, len(pair.confidences)), 3)
        min_dist_px = round(min(pair.distances_px), 2) if pair.distances_px else None
        dist_m = (
            self.arena_analyzer.pixels_to_meters(min_dist_px)
            if min_dist_px is not None
            else None
        )
        review_status = (
            "uncertain"
            if (final_type == "uncertain_interaction" or is_borderline_foul)
            else "pending"
        )
        safety_reason_final = pair.safety_reason
        if is_borderline_foul and safety_reason_final and not safety_reason_final.startswith("PROVISIONAL"):
            safety_reason_final = f"PROVISIONAL (Review 2D Overlap, lock={motion_lock:.2f}): {safety_reason_final}"
        if final_type == "sustained_apparent_contact":
            action_label = "bull_holding"
        elif final_type in ("possible_anatomical_contact", "general_bull_contact"):
            action_label = "apparent_contact"
        elif final_type == "person_near_bull":
            action_label = "near_bull"
        else:
            action_label = "uncertain_contact"

        return InteractionEvent(
            event_id=pair.event_id,
            session_id=self.session_id,
            bull_id=pair.bull_id,
            tamer_id=pair.tamer_id,
            event_type=final_type,  # type: ignore[arg-type]
            anatomical_region=pair.anatomical_region,  # type: ignore[arg-type]
            action_label=action_label,
            wrist=pair.wrist,  # type: ignore[arg-type]
            start_seconds=round(pair.start_seconds, 3),
            end_seconds=round(pair.last_seconds, 3),
            duration_seconds=dur,
            confidence=avg_conf,
            frame_confidences=[round(float(c), 3) for c in pair.confidences],
            frame_index=pair.start_frame,
            end_frame_index=pair.last_frame,
            safety_review_flag=pair.safety_flag,
            safety_reason=safety_reason_final,
            review_status=review_status,  # type: ignore[arg-type]
            screenshot_path=pair.screenshot_path,
            concurrent_count=pair.max_concurrent,
            distance_pixels=min_dist_px,
            distance_meters=dist_m,
        )

    def flush_all(self) -> List[InteractionEvent]:
        """Finalize all remaining active interactions at end of video or cancellation."""
        finalized: List[InteractionEvent] = []
        for pair in list(self._active.values()):
            ev = self._finalize_pair(pair)
            if ev is not None:
                self.completed_events.append(ev)
                finalized.append(ev)
        self._active.clear()
        return finalized

    def reclassify_event_from_anatomies(
        self,
        ev: InteractionEvent,
        frame: np.ndarray,
        bull_bbox: Tuple[float, float, float, float],
        tamer_bbox: Optional[Tuple[float, float, float, float]],
        wrist_point: Optional[Tuple[float, float]],
        anatomies: List[Dict[str, Any]],
    ) -> bool:
        """
        Stage-2 RF-DETR reclassification for a candidate interaction snapshot:
        classifies bull_hump (GOOD) vs bull_horn/bull_tail/bull_hind_legs (FOUL)
        using tight physical contact thresholds and refreshes annotated evidence JPEG.
        """
        if not anatomies:
            return False
        frame_h = int(frame.shape[0]) if frame is not None and hasattr(frame, "shape") else 0
        if tamer_bbox is not None and _is_foreground_spectator(bull_bbox, tamer_bbox, frame_h, []):
            return False

        b_diag = math.hypot(bull_bbox[2] - bull_bbox[0], bull_bbox[3] - bull_bbox[1])
        anat_thresh_px = max(12.0, b_diag * 0.028)
        foul_anat_thresh_px = max(6.0, b_diag * 0.015)
        matched_anat: Optional[Dict[str, Any]] = None
        best_dist = float("inf")

        if wrist_point is not None and ev.wrist != "unknown":
            wx, wy = wrist_point
            for anat in anatomies:
                d = _point_to_bbox_distance(wx, wy, anat["bbox"])
                is_foul_part = anat["label"] in FOUL_ANATOMY_REGIONS
                if is_foul_part:
                    if d > foul_anat_thresh_px or (ev.duration_seconds or 0.0) < MIN_FOUL_DURATION_SECONDS:
                        continue
                elif d > anat_thresh_px:
                    continue
                if d < best_dist:
                    best_dist = d
                    matched_anat = anat
            if matched_anat is None:
                # Tight radius protects against false fouls; allow wider hump check when torso/arm hugs hump
                hump = next(
                    (
                        a
                        for a in anatomies
                        if a["label"] == "bull_hump"
                        and (
                            _point_to_bbox_distance(wx, wy, a["bbox"]) <= max(32.0, b_diag * 0.075)
                            or (tamer_bbox is not None and _bbox_distance(tamer_bbox, a["bbox"]) <= 8.0)
                        )
                    ),
                    None,
                )
                if hump is None:
                    return False
                matched_anat = hump
        elif tamer_bbox is not None:
            hump = next(
                (
                    a
                    for a in anatomies
                    if a["label"] == "bull_hump"
                    and _bbox_distance(tamer_bbox, a["bbox"]) <= anat_thresh_px
                ),
                None,
            )
            if hump is None:
                return False
            matched_anat = hump
        else:
            return False

        region = matched_anat["label"]
        ev.anatomical_region = region  # type: ignore[assignment]
        safety_flag, safety_reason = evaluate_safety_observation(
            region, ev.concurrent_count, ev.event_type
        )
        if safety_flag:
            ev.safety_review_flag = True
            ev.safety_reason = safety_reason or ev.safety_reason
            if ev.action_label == "near_bull":
                ev.event_type = "possible_anatomical_contact"  # type: ignore[assignment]
                ev.action_label = "apparent_contact"
        elif region == "bull_hump" and ev.action_label == "near_bull":
            # Promote near_bull observations confirmed by RF-DETR on bull_hump into real hold candidates
            if (ev.duration_seconds or 0.0) > 0.0:
                ev.event_type = "sustained_apparent_contact"  # type: ignore[assignment]
                ev.action_label = "bull_holding"
            else:
                ev.event_type = "possible_anatomical_contact"  # type: ignore[assignment]
                ev.action_label = "apparent_contact"

        if region == "bull_hump":
            lbl = f"GOOD HUMP HOLD: {ev.bull_id} <-> {ev.tamer_id}"
        elif region in ("bull_horn", "bull_tail", "bull_hind_legs"):
            ptag = region.replace("bull_", "").upper()
            lbl = f"FOUL FOUND ({ptag}): {ev.bull_id} <-> {ev.tamer_id}"
        else:
            lbl = f"{ev.bull_id} <-> {ev.tamer_id}"

        ev.screenshot_path = self._save_event_screenshot(
            ev.event_id,
            frame,
            bull_bbox,
            tamer_bbox=tamer_bbox,
            bull_id=ev.bull_id,
            tamer_id=ev.tamer_id,
            wrist_point=wrist_point,
            label_text=lbl,
            anatomy_bbox=matched_anat["bbox"],
            anatomy_label=region,
        )
        return True
