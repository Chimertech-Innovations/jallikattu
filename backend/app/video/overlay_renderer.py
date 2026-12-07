"""Consistent color-coded video overlay renderer matching the dashboard design system."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.schemas.models import ArenaConfiguration, OverlayPreferences


# BGR colors matching frontend Tailwind/design tokens:
# Emerald (#10B981), Blue (#3B82F6), Cyan (#06B6D4), Amber (#F59E0B), Red (#EF4444)
COLOR_BULL = (129, 185, 16)       # #10B981
COLOR_TAMER = (246, 130, 59)      # #3B82F6
COLOR_LEFT_WRIST = (212, 182, 6)  # #06B6D4
COLOR_RIGHT_WRIST = (11, 158, 245)  # #F59E0B
COLOR_SKELETON = (226, 232, 240)  # #E2E8F0
COLOR_SAFETY = (68, 68, 239)      # #EF4444
COLOR_ARENA = (129, 185, 16)      # #10B981
COLOR_ENTRY_LINE = (212, 182, 6)  # #06B6D4
COLOR_EXIT_LINE = (11, 158, 245)  # #F59E0B
COLOR_EXCLUSION = (100, 116, 139) # #64748B

ANATOMY_COLORS: Dict[str, Tuple[int, int, int]] = {
    "bull_hump": (129, 185, 16),
    "bull_horn": (68, 68, 239),
    "bull_tail": (11, 158, 245),
    "bull_hind_legs": (168, 85, 247),
}

COCO_SKELETON_EDGES: List[Tuple[int, int]] = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]


def _draw_label(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (255, 255, 255),
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    x = max(2, min(x, img.shape[1] - tw - 8))
    y = max(th + 6, min(y, img.shape[0] - 4))
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y + baseline), bg_color, -1)
    cv2.putText(img, text, (x + 3, y - 3), font, scale, text_color, thickness, cv2.LINE_AA)


def render_overlays(
    frame: np.ndarray,
    bulls: List[Dict[str, Any]],
    tamers: List[Dict[str, Any]],
    anatomies: List[Dict[str, Any]],
    active_interactions: List[Dict[str, Any]],
    arena: ArenaConfiguration,
    overlays: OverlayPreferences,
    timestamp_seconds: float,
) -> np.ndarray:
    """Render configured overlays onto a copy of frame."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    is_simplified = overlays.mode == "simplified"

    # 1. Arena ROI & exclusions
    if overlays.show_arena_boundaries:
        if arena.arena_roi and arena.arena_roi.enabled and len(arena.arena_roi.points) >= 3:
            pts = np.array(
                [[int(p.x * w), int(p.y * h)] for p in arena.arena_roi.points], dtype=np.int32
            )
            cv2.polylines(canvas, [pts], isClosed=True, color=COLOR_ARENA, thickness=2)
            _draw_label(canvas, "Arena ROI", (pts[0][0], pts[0][1]), COLOR_ARENA)

        for region in arena.spectator_exclusions + arena.logo_exclusions:
            if region.enabled and len(region.points) >= 3:
                pts = np.array(
                    [[int(p.x * w), int(p.y * h)] for p in region.points], dtype=np.int32
                )
                cv2.polylines(canvas, [pts], isClosed=True, color=COLOR_EXCLUSION, thickness=1)

    # 2. Entry / Exit lines
    if overlays.show_counting_lines:
        for line, color, label in (
            (arena.entry_line, COLOR_ENTRY_LINE, "ENTRY LINE"),
            (arena.exit_line, COLOR_EXIT_LINE, "EXIT LINE"),
        ):
            if line and line.enabled:
                p1 = (int(line.start.x * w), int(line.start.y * h))
                p2 = (int(line.end.x * w), int(line.end.y * h))
                cv2.line(canvas, p1, p2, color, 2, cv2.LINE_AA)
                _draw_label(canvas, label, p1, color)

    # 3. Bulls
    for bull in bulls:
        x1, y1, x2, y2 = [int(v) for v in bull["bbox"]]
        if overlays.show_bull_boxes:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_BULL, 2)
        if overlays.show_bull_ids:
            lbl = bull["bull_id"]
            if overlays.show_confidence and not is_simplified:
                lbl = f"{lbl} {bull.get('conf', 0.0):.2f}"
            _draw_label(canvas, lbl, (x1, y1), COLOR_BULL)

    # 4. Bull Anatomy (if enabled and not hidden)
    if not is_simplified:
        for anat in anatomies:
            cls_name = anat["label"]
            show_flag = (
                (cls_name == "bull_hump" and overlays.show_hump)
                or (cls_name == "bull_horn" and overlays.show_horn)
                or (cls_name == "bull_tail" and overlays.show_tail)
                or (cls_name == "bull_hind_legs" and overlays.show_hind_legs)
            )
            if not show_flag:
                continue
            ax1, ay1, ax2, ay2 = [int(v) for v in anat["bbox"]]
            color = ANATOMY_COLORS.get(cls_name, COLOR_BULL)
            cv2.rectangle(canvas, (ax1, ay1), (ax2, ay2), color, 2)
            lbl = cls_name.replace("bull_", "")
            if overlays.show_confidence:
                lbl = f"{lbl} {anat['conf']:.2f}"
            _draw_label(canvas, lbl, (ax1, ay1), color)

    # 5. Tamers & Human Pose
    for tamer in tamers:
        x1, y1, x2, y2 = [int(v) for v in tamer["bbox"]]
        if overlays.show_tamer_boxes:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOR_TAMER, 2)
        if overlays.show_tamer_ids:
            lbl = tamer["tamer_id"]
            if overlays.show_confidence and not is_simplified:
                lbl = f"{lbl} {tamer.get('conf', 0.0):.2f}"
            _draw_label(canvas, lbl, (x1, y1), COLOR_TAMER)

        kpts = tamer.get("keypoints")
        if kpts:
            if overlays.show_skeleton and not is_simplified:
                for i, j in COCO_SKELETON_EDGES:
                    if i < len(kpts) and j < len(kpts):
                        kp_a, kp_b = kpts[i], kpts[j]
                        if kp_a.get("visible") and kp_b.get("visible"):
                            cv2.line(
                                canvas,
                                (int(kp_a["x"]), int(kp_a["y"])),
                                (int(kp_b["x"]), int(kp_b["y"])),
                                COLOR_SKELETON,
                                1,
                                cv2.LINE_AA,
                            )

            if overlays.show_left_wrist and len(kpts) > 9 and kpts[9].get("visible"):
                lx, ly = int(kpts[9]["x"]), int(kpts[9]["y"])
                cv2.circle(canvas, (lx, ly), 6, COLOR_LEFT_WRIST, -1, cv2.LINE_AA)
                cv2.circle(canvas, (lx, ly), 8, (255, 255, 255), 1, cv2.LINE_AA)
                if not is_simplified:
                    _draw_label(canvas, "L-W", (lx + 6, ly), COLOR_LEFT_WRIST, (15, 23, 42))

            if overlays.show_right_wrist and len(kpts) > 10 and kpts[10].get("visible"):
                rx, ry = int(kpts[10]["x"]), int(kpts[10]["y"])
                cv2.circle(canvas, (rx, ry), 6, COLOR_RIGHT_WRIST, -1, cv2.LINE_AA)
                cv2.circle(canvas, (rx, ry), 8, (255, 255, 255), 1, cv2.LINE_AA)
                if not is_simplified:
                    _draw_label(canvas, "R-W", (rx + 6, ry), COLOR_RIGHT_WRIST, (15, 23, 42))

    # 6. Active interactions
    if overlays.show_interactions:
        for inter in active_interactions:
            wp = inter.get("wrist_point")
            tp = inter.get("target_point")
            if wp and tp:
                color = COLOR_SAFETY if inter.get("safety_review_flag") else COLOR_RIGHT_WRIST
                cv2.line(
                    canvas,
                    (int(wp[0]), int(wp[1])),
                    (int(tp[0]), int(tp[1])),
                    color,
                    2,
                    cv2.LINE_AA,
                )
                mid = (int((wp[0] + tp[0]) / 2), int((wp[1] + tp[1]) / 2))
                lbl = f"{inter['tamer_id']}->{inter['bull_id']} ({inter.get('anatomical_region') or 'contact'})"
                _draw_label(canvas, lbl, mid, color)

    # 7. Timestamp watermark
    mins = int(timestamp_seconds // 60)
    secs = timestamp_seconds % 60.0
    ts_str = f"t={mins:02d}:{secs:05.2f}"
    _draw_label(canvas, ts_str, (10, h - 12), (15, 23, 42))

    return canvas
