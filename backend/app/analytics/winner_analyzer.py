"""Jallikattu Winner Analysis engine evaluating hump holds, distance, duration, jumps, and fouls."""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from app.analytics.arena_analyzer import ArenaAnalyzer
from app.config import resolve_ffmpeg_executable
from app.schemas.models import (
    ArenaConfiguration,
    BullRecord,
    InteractionEvent,
    PredictedWinnerResult,
    TamerAttemptEvaluation,
    WinnerAnalysisResult,
)
from app.utils.logging_utils import logger


@dataclass
class BullTrajectorySample:
    timestamp_seconds: float
    cx: float
    cy: float
    top_y: float
    height: float


class BullTrajectoryTracker:
    """Stores per-bull trajectory samples for jump counting and displacement measurement."""

    def __init__(self, frame_width: int, frame_height: int) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.frame_diag = math.hypot(frame_width, frame_height)
        self.samples: Dict[str, List[BullTrajectorySample]] = {}
        self.exit_blocking_tamers: Dict[str, Set[str]] = {}
        self.foul_tamers: Dict[str, Set[str]] = {}

    def record_frame(
        self,
        bulls: List[Dict[str, Any]],
        tamers: List[Dict[str, Any]],
        arena: ArenaConfiguration,
        timestamp_seconds: float,
    ) -> None:
        for b in bulls:
            bid = b["bull_id"]
            x1, y1, x2, y2 = b["bbox"]
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            bh = max(1.0, y2 - y1)
            self.samples.setdefault(bid, []).append(
                BullTrajectorySample(
                    timestamp_seconds=float(timestamp_seconds),
                    cx=float(cx),
                    cy=float(cy),
                    top_y=float(y1),
                    height=float(bh),
                )
            )

            # Check exit-line blocking if exit line is configured & enabled
            if arena.exit_line and arena.exit_line.enabled:
                ex1 = arena.exit_line.start.x * self.frame_width
                ey1 = arena.exit_line.start.y * self.frame_height
                ex2 = arena.exit_line.end.x * self.frame_width
                ey2 = arena.exit_line.end.y * self.frame_height
                d_bull_exit = _point_to_segment_distance(cx, cy, ex1, ey1, ex2, ey2)
                if d_bull_exit <= max(60.0, self.frame_diag * 0.16):
                    for t in tamers:
                        tx1, ty1, tx2, ty2 = t["bbox"]
                        tcx, tcy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
                        d_tamer_exit = _point_to_segment_distance(tcx, tcy, ex1, ey1, ex2, ey2)
                        if d_tamer_exit <= max(35.0, self.frame_diag * 0.06):
                            self.exit_blocking_tamers.setdefault(bid, set()).add(t["tamer_id"])

    def record_foul_detections(
        self,
        foul_boxes: List[Tuple[float, float, float, float]],
        bulls: List[Dict[str, Any]],
        tamers: List[Dict[str, Any]],
    ) -> None:
        if not foul_boxes:
            return
        for fx1, fy1, fx2, fy2 in foul_boxes:
            fcx, fcy = (fx1 + fx2) / 2.0, (fy1 + fy2) / 2.0
            near_bull = None
            best_b = float("inf")
            for b in bulls:
                bx1, by1, bx2, by2 = b["bbox"]
                d = math.hypot(fcx - (bx1 + bx2) / 2.0, fcy - (by1 + by2) / 2.0)
                if d < best_b and d <= max(80.0, self.frame_diag * 0.25):
                    best_b = d
                    near_bull = b["bull_id"]
            if not near_bull:
                continue
            for t in tamers:
                tx1, ty1, tx2, ty2 = t["bbox"]
                d_t = math.hypot(fcx - (tx1 + tx2) / 2.0, fcy - (ty1 + ty2) / 2.0)
                if d_t <= max(70.0, self.frame_diag * 0.15):
                    self.foul_tamers.setdefault(near_bull, set()).add(t["tamer_id"])

    def detect_jumps(self, bull_id: str) -> List[float]:
        """Detect bull jump timestamps from vertical upward-then-downward bounding box oscillation."""
        pts = self.samples.get(bull_id, [])
        if len(pts) < 5:
            return []

        heights = sorted(p.height for p in pts)
        median_h = heights[len(heights) // 2]
        min_amp = max(14.0, median_h * 0.15)

        # 3-tap moving average on top_y to reduce frame-to-frame detector jitter
        smoothed: List[float] = []
        for i in range(len(pts)):
            lo = max(0, i - 1)
            hi = min(len(pts), i + 2)
            smoothed.append(sum(pts[j].top_y for j in range(lo, hi)) / float(hi - lo))

        jumps: List[float] = []
        last_jump_ts = -10.0
        for i in range(1, len(pts) - 1):
            ts = pts[i].timestamp_seconds
            if ts - last_jump_ts < 0.65:
                continue
            # Local minimum of top_y = highest upward peak of the bull
            if smoothed[i] <= smoothed[i - 1] and smoothed[i] <= smoothed[i + 1]:
                # Compare against baseline before and after within ~1.5s window
                pre_vals = [
                    smoothed[j]
                    for j in range(max(0, i - 6), i)
                    if ts - pts[j].timestamp_seconds <= 1.5
                ]
                post_vals = [
                    smoothed[j]
                    for j in range(i + 1, min(len(pts), i + 7))
                    if pts[j].timestamp_seconds - ts <= 1.5
                ]
                if pre_vals and post_vals:
                    rise = max(pre_vals) - smoothed[i]
                    fall = max(post_vals) - smoothed[i]
                    if rise >= min_amp and fall >= min_amp * 0.7:
                        jumps.append(round(ts, 2))
                        last_jump_ts = ts
        return jumps

    def compute_distance_pixels(
        self, bull_id: str, start_seconds: Optional[float] = None, end_seconds: Optional[float] = None
    ) -> float:
        pts = self.samples.get(bull_id, [])
        if start_seconds is not None or end_seconds is not None:
            pts = [
                p
                for p in pts
                if (start_seconds is None or p.timestamp_seconds >= start_seconds - 0.05)
                and (end_seconds is None or p.timestamp_seconds <= end_seconds + 0.05)
            ]
        if len(pts) < 2:
            return 0.0

        total_px = 0.0
        max_step = max(80.0, self.frame_diag * 0.45)
        for i in range(1, len(pts)):
            step = math.hypot(pts[i].cx - pts[i - 1].cx, pts[i].cy - pts[i - 1].cy)
            if 2.0 <= step <= max_step:
                total_px += step
        return round(total_px, 1)


def _point_to_segment_distance(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    vx, vy = x2 - x1, y2 - y1
    wx, wy = px - x1, py - y1
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-6:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len_sq))
    proj_x = x1 + t * vx
    proj_y = y1 + t * vy
    return math.hypot(px - proj_x, py - proj_y)


def extract_evidence_clip(
    source_video: Path,
    output_clip: Path,
    start_seconds: float,
    end_seconds: float,
    min_duration_seconds: float = 10.0,
    max_duration_seconds: float = 15.0,
    stream_copy: bool = False,
) -> Optional[str]:
    """Extract a browser-playable 10-15s H.264 MP4 highlight clip using fast FFmpeg seek."""
    ffmpeg_exe = resolve_ffmpeg_executable()
    if not ffmpeg_exe or not source_video.exists():
        return None

    # Highlight window: ~4.0s pre-roll + event duration + ~5.5s post-roll, clamped to [10s, 15s]
    clip_start = max(0.0, round(start_seconds - 4.0, 2))
    raw_end = round(end_seconds + 5.5, 2)
    clip_dur = min(
        float(max_duration_seconds),
        max(float(min_duration_seconds), round(raw_end - clip_start, 2)),
    )

    output_clip.parent.mkdir(parents=True, exist_ok=True)
    if stream_copy and source_video.suffix.lower() in (".mp4", ".mov"):
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{clip_start:.2f}",
            "-i",
            str(source_video),
            "-t",
            f"{clip_dur:.2f}",
            "-an",
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            str(output_clip),
        ]
    else:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{clip_start:.2f}",
            "-i",
            str(source_video),
            "-t",
            f"{clip_dur:.2f}",
            "-an",
            "-vf",
            "scale='min(854,iw)':-2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_clip),
        ]
    try:
        subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=True,
        )
        if output_clip.exists() and output_clip.stat().st_size > 0:
            return str(output_clip)
    except Exception as exc:
        logger.warning("Failed to extract evidence clip %s: %s", output_clip.name, exc)
    return None


FOUL_ANATOMICAL_REGIONS = ("bull_horn", "bull_tail", "bull_hind_legs")


def extract_event_evidence_clips(
    events: List[InteractionEvent],
    source_video: Optional[Path],
    clips_dir: Path,
) -> int:
    """
    Extract short playable MP4 evidence clips for every detected bull-holding episode
    and every detected foul (horn/tail/hind_legs), deduplicating simultaneous left/right
    wrist intervals for identical (bull_id, tamer_id, window) pairs.
    """
    if not events or source_video is None or not source_video.exists():
        return 0
    if not resolve_ffmpeg_executable():
        return 0

    generated_cache: Dict[Tuple[str, str, int, int, str], Optional[str]] = {}
    extracted = 0
    for ev in events:
        if ev.review_status == "rejected":
            continue
        is_foul = ev.anatomical_region in FOUL_ANATOMICAL_REGIONS
        is_hold = (
            ev.event_type != "person_near_bull"
            and (
                ev.action_label in ("bull_holding", "apparent_contact")
                or ev.anatomical_region == "bull_hump"
            )
        )
        if not (is_foul or is_hold):
            continue
        start_s = float(ev.start_seconds)
        end_s = float(ev.end_seconds if ev.end_seconds is not None else start_s)
        kind = "foul" if is_foul else "hold"
        cache_key = (ev.bull_id, ev.tamer_id, int(round(start_s * 2)), int(round(end_s * 2)), kind)
        if cache_key in generated_cache:
            clip_path = generated_cache[cache_key]
        else:
            prefix = "foul" if is_foul else "hold"
            out_file = clips_dir / f"{prefix}_{ev.event_id}.mp4"
            clip_path = extract_evidence_clip(
                source_video,
                out_file,
                start_s,
                end_s,
                max_duration_seconds=20.0,
            )
            generated_cache[cache_key] = clip_path
            if clip_path:
                extracted += 1
        if clip_path:
            ev.evidence_clip_path = clip_path
    return extracted


def evaluate_session_winners(
    session_id: str,
    bulls: List[BullRecord],
    events: List[InteractionEvent],
    trajectory_tracker: BullTrajectoryTracker,
    arena_analyzer: ArenaAnalyzer,
    anatomy_available: bool,
    video_duration_seconds: float,
    clips_dir: Optional[Path] = None,
    evidence_source_video: Optional[Path] = None,
) -> List[WinnerAnalysisResult]:
    """
    Apply Jallikattu tamer-winning, bull-winning, and disqualification rules
    strictly from observed data without treating wrist proximity alone as a hold.
    """
    events_by_bull: Dict[str, List[InteractionEvent]] = {}
    for ev in events:
        events_by_bull.setdefault(ev.bull_id, []).append(ev)

    cal_enabled = arena_analyzer.pixels_per_meter is not None
    results: List[WinnerAnalysisResult] = []

    for bull in bulls:
        bid = bull.bull_id
        bevs = [e for e in events_by_bull.get(bid, []) if e.review_status != "rejected"]
        jump_times = trajectory_tracker.detect_jumps(bid)
        total_jumps = len(jump_times)
        total_bull_dist_px = trajectory_tracker.compute_distance_pixels(
            bid, bull.first_seen_seconds, bull.last_seen_seconds
        )
        total_bull_dist_m = arena_analyzer.pixels_to_meters(total_bull_dist_px)

        # Group non-proximity contact events by tamer
        contact_by_tamer: Dict[str, List[InteractionEvent]] = {}
        uncertain_events_for_bull: List[InteractionEvent] = []

        for ev in bevs:
            if ev.event_type == "person_near_bull":
                continue  # Proximity alone is NEVER treated as confirmed holding
            if ev.event_type == "uncertain_interaction" and ev.review_status != "confirmed":
                uncertain_events_for_bull.append(ev)
                continue
            contact_by_tamer.setdefault(ev.tamer_id, []).append(ev)

        exit_blockers = trajectory_tracker.exit_blocking_tamers.get(bid, set())
        foul_tamers = trajectory_tracker.foul_tamers.get(bid, set())
        all_candidate_tamers = sorted(
            set(contact_by_tamer.keys()) | exit_blockers | foul_tamers
        )

        attempt_evals: List[TamerAttemptEvaluation] = []
        for tid in all_candidate_tamers:
            tevs = sorted(contact_by_tamer.get(tid, []), key=lambda x: x.start_seconds)

            # Collect rule violations for this tamer
            violations: List[str] = []
            for ev in tevs:
                is_confirmed_or_sustained = (
                    ev.review_status == "confirmed"
                    or (ev.duration_seconds or 0.0) >= 0.25
                    or ev.event_type in ("sustained_apparent_contact", "possible_anatomical_contact")
                )
                if not is_confirmed_or_sustained:
                    continue
                if ev.anatomical_region == "bull_horn" and "horn_hold" not in violations:
                    violations.append("horn_hold")
                elif ev.anatomical_region == "bull_tail" and "tail_hold" not in violations:
                    violations.append("tail_hold")
                elif ev.anatomical_region == "bull_hind_legs" and "leg_hold" not in violations:
                    violations.append("leg_hold")

            if tid in exit_blockers and "exit_blocking" not in violations:
                violations.append("exit_blocking")
            if tid in foul_tamers and "physical_abuse" not in violations:
                violations.append("physical_abuse")

            # Merge continuous holding intervals for this tamer (excluding non-holding violations)
            hold_evs = [
                ev
                for ev in tevs
                if (
                    ev.action_label == "bull_holding"
                    or ev.event_type in ("sustained_apparent_contact", "possible_anatomical_contact")
                    or ev.review_status == "confirmed"
                )
                and ev.anatomical_region in ("bull_hump", "general_body", None)
            ]

            intervals: List[Dict[str, Any]] = []
            for ev in hold_evs:
                ev_start = ev.start_seconds
                ev_end = ev.end_seconds if ev.end_seconds is not None else ev_start
                if (
                    intervals
                    and ev_start <= intervals[-1]["end"] + 1.5
                ):
                    intervals[-1]["end"] = max(intervals[-1]["end"], ev_end)
                    intervals[-1]["events"].append(ev)
                else:
                    intervals.append({"start": ev_start, "end": ev_end, "events": [ev]})

            if intervals:
                best_int = max(intervals, key=lambda iv: (iv["end"] - iv["start"], len(iv["events"])))
                h_start = best_int["start"]
                h_end = best_int["end"]
                h_dur = round(max(0.0, h_end - h_start), 2)
                int_evs: List[InteractionEvent] = best_int["events"]
                hump_verified = anatomy_available and any(
                    e.anatomical_region == "bull_hump" for e in int_evs
                )
                h_dist_px = trajectory_tracker.compute_distance_pixels(bid, h_start, h_end)
                h_dist_m = arena_analyzer.pixels_to_meters(h_dist_px)
                h_jumps = sum(1 for jt in jump_times if h_start <= jt <= h_end)
                confs = [e.confidence for e in int_evs if e.confidence is not None]
                avg_c = round(sum(confs) / len(confs), 3) if confs else 0.0
                shots = [e.screenshot_path for e in int_evs if e.screenshot_path][:4]
                ev_ids = [e.event_id for e in int_evs]
            else:
                h_start = tevs[0].start_seconds if tevs else bull.first_seen_seconds
                h_end = tevs[-1].end_seconds or tevs[-1].start_seconds if tevs else bull.last_seen_seconds
                h_dur = 0.0
                hump_verified = False
                h_dist_px = 0.0
                h_dist_m = 0.0 if cal_enabled else None
                h_jumps = 0
                confs = [e.confidence for e in tevs if e.confidence is not None]
                avg_c = round(sum(confs) / len(confs), 3) if confs else 0.0
                shots = [e.screenshot_path for e in tevs if e.screenshot_path][:3]
                ev_ids = [e.event_id for e in tevs]

            satisfied: List[str] = []
            if hump_verified and not violations:
                if h_dist_m is not None and h_dist_m >= 15.0:
                    satisfied.append("distance_15m")
                if h_dur >= 30.0:
                    satisfied.append("duration_30s")
                if h_jumps >= 3:
                    satisfied.append("three_bull_jumps")

            if violations:
                t_status = "disqualified"
            elif satisfied:
                t_status = "winning_candidate"
            elif not anatomy_available and h_dur > 0:
                t_status = "uncertain"
            else:
                t_status = "unsuccessful"

            attempt_evals.append(
                TamerAttemptEvaluation(
                    tamer_id=tid,
                    hold_start_seconds=round(h_start, 2),
                    hold_end_seconds=round(h_end, 2),
                    holding_duration_seconds=h_dur,
                    hump_hold_verified=hump_verified,
                    distance_travelled_pixels=h_dist_px,
                    distance_travelled_meters=h_dist_m,
                    jumps_during_hold=h_jumps,
                    winning_criteria_satisfied=satisfied,
                    rule_violations=violations,
                    attempt_status=t_status,  # type: ignore[arg-type]
                    confidence=avg_c,
                    event_ids=ev_ids,
                    screenshots=shots,
                )
            )

        # Determine Bull-level Winner Result
        winners = [a for a in attempt_evals if a.attempt_status == "winning_candidate"]
        disqualified_attempts = [a for a in attempt_evals if a.attempt_status == "disqualified"]
        best_attempt = (
            max(winners, key=lambda a: (len(a.winning_criteria_satisfied), a.holding_duration_seconds))
            if winners
            else (
                max(attempt_evals, key=lambda a: (a.holding_duration_seconds, a.confidence))
                if attempt_evals
                else None
            )
        )

        all_violations = sorted({v for a in attempt_evals for v in a.rule_violations})
        uncertainty_reasons: List[str] = []

        cut_off_mid_hold = bool(
            best_attempt
            and video_duration_seconds > 0
            and bull.last_seen_seconds >= video_duration_seconds - 1.2
            and best_attempt.hold_end_seconds >= bull.last_seen_seconds - 1.0
        )

        if not anatomy_available and (attempt_evals or uncertain_events_for_bull):
            uncertainty_reasons.append(
                "Custom bull anatomy model (models/best.pt) not loaded — hump vs horn/tail/leg contact cannot be verified automatically."
            )
        if not cal_enabled and best_attempt and best_attempt.holding_duration_seconds >= 2.0 and not winners:
            uncertainty_reasons.append(
                "Planar distance calibration unavailable — 15-metre travel rule cannot be measured in metres."
            )
        if cut_off_mid_hold:
            uncertainty_reasons.append(
                "Video footage ends while tamer contact is still active — outcome incomplete."
            )
        if uncertain_events_for_bull and not winners and not disqualified_attempts:
            uncertainty_reasons.append(
                f"{len(uncertain_events_for_bull)} uncertain/occluded contact observation(s) require manual review."
            )

        predicted_result: PredictedWinnerResult
        uncertain = False

        if winners:
            predicted_result = "Tamer Likely Won"
            if cut_off_mid_hold or best_attempt.confidence < 0.50:  # type: ignore[union-attr]
                uncertain = True
        elif disqualified_attempts and len(disqualified_attempts) == len(attempt_evals):
            if not anatomy_available and not any(
                v in ("exit_blocking", "physical_abuse") for v in all_violations
            ):
                predicted_result = "Manual Review Required"
                uncertain = True
            else:
                predicted_result = "Tamer Disqualified"
                uncertain = len(uncertainty_reasons) > 0
        elif uncertainty_reasons:
            predicted_result = "Manual Review Required"
            uncertain = True
        elif not attempt_evals and not uncertain_events_for_bull:
            # No tamer managed any contact; check if footage ended cleanly
            if video_duration_seconds > 0 and bull.last_seen_seconds >= video_duration_seconds - 0.8 and (bull.last_seen_seconds - bull.first_seen_seconds) < 3.0:
                predicted_result = "Manual Review Required"
                uncertain = True
                uncertainty_reasons.append("Bull appeared briefly near end of clip — footage may be incomplete.")
            else:
                predicted_result = "Bull Likely Won"
                uncertain = False
        elif anatomy_available and not winners and not cut_off_mid_hold and not uncertain_events_for_bull:
            predicted_result = "Bull Likely Won"
            uncertain = not cal_enabled and bool(
                best_attempt and best_attempt.holding_duration_seconds >= 2.0
            )
            if uncertain:
                predicted_result = "Manual Review Required"
        else:
            predicted_result = "Manual Review Required"
            uncertain = True

        # Evidence window, screenshots, AI confidence, and playable evidence clip
        if best_attempt:
            ev_start = best_attempt.hold_start_seconds
            ev_end = best_attempt.hold_end_seconds
            ev_shots = list(best_attempt.screenshots)
            obs_hold_dur = best_attempt.holding_duration_seconds
            obs_dist_px = best_attempt.distance_travelled_pixels
            obs_dist_m = best_attempt.distance_travelled_meters
            obs_hold_jumps = best_attempt.jumps_during_hold
            win_criteria = best_attempt.winning_criteria_satisfied
            ai_conf = round(
                min(0.95, max(0.35, (bull.avg_confidence + best_attempt.confidence) / 2.0)),
                3,
            )
        else:
            ev_start = bull.first_seen_seconds
            ev_end = bull.last_seen_seconds
            ev_shots = [bull.thumbnail_path] if bull.thumbnail_path else []
            if uncertain_events_for_bull:
                ev_shots.extend(
                    [e.screenshot_path for e in uncertain_events_for_bull[:3] if e.screenshot_path]
                )
            obs_hold_dur = 0.0
            obs_dist_px = total_bull_dist_px
            obs_dist_m = total_bull_dist_m
            obs_hold_jumps = 0
            win_criteria = []
            ai_conf = round(bull.avg_confidence, 3)

        if uncertain:
            ai_conf = round(min(ai_conf, 0.65), 3)

        clip_path: Optional[str] = None
        # Reuse already-extracted event evidence clip when possible to avoid redundant FFmpeg work
        existing_clip = next(
            (e.evidence_clip_path for e in bevs if e.evidence_clip_path and Path(e.evidence_clip_path).exists()),
            None,
        )
        if existing_clip and best_attempt is not None:
            clip_path = existing_clip
        elif clips_dir is not None and evidence_source_video is not None:
            has_key_action = bool(best_attempt or all_violations or uncertain_events_for_bull)
            clip_path = extract_evidence_clip(
                evidence_source_video,
                clips_dir / f"{bid}_evidence.mp4",
                ev_start,
                ev_end if has_key_action else (ev_start + 2.0),
                max_duration_seconds=10.0 if has_key_action else 3.5,
                stream_copy=False,
            )

        results.append(
            WinnerAnalysisResult(
                bull_id=bid,
                session_id=session_id,
                bull_breed=bull.breed,
                bull_breed_confidence=bull.breed_confidence,
                associated_tamer_id=best_attempt.tamer_id if best_attempt else None,
                observed_holding_duration_seconds=obs_hold_dur,
                distance_travelled_meters=obs_dist_m,
                distance_travelled_pixels=obs_dist_px,
                calibration_available=cal_enabled,
                observed_bull_jump_count=total_jumps,
                hold_jump_count=obs_hold_jumps,
                jump_timestamps=jump_times,
                winning_criteria_satisfied=win_criteria,
                rule_violations=all_violations,
                predicted_result=predicted_result,
                uncertain=uncertain,
                uncertainty_reasons=uncertainty_reasons,
                ai_confidence=ai_conf,
                provisional=True,
                evidence_start_seconds=round(ev_start, 2),
                evidence_end_seconds=round(ev_end, 2),
                evidence_screenshots=ev_shots,
                evidence_clip_path=clip_path,
                attempt_evaluations=attempt_evals,
            )
        )

    return results
