"""End-to-end bounded-memory frame processing pipeline for Jallikattu video analysis."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2

from app.analytics.arena_analyzer import ArenaAnalyzer
from app.analytics.event_counter import build_session_analytics
from app.analytics.interaction_analyzer import (
    InteractionAnalyzer,
    _is_upper_body_hump_embrace,
)
from app.analytics.report_generator import save_session_reports
from app.analytics.winner_analyzer import (
    BullTrajectoryTracker,
    evaluate_session_winners,
    extract_event_evidence_clips,
)
from app.config import settings
from app.inference.anatomy_detector import AnatomyDetector, associate_anatomy_to_bulls
from app.inference.model_manager import ModelManager
from app.inference.object_detector import ObjectDetection, ObjectDetector
from app.inference.pose_detector import PoseDetector, compute_iou, match_pose_to_bbox
from app.repositories.local_repository import LocalRepository
from app.schemas.models import (
    AnalysisConfiguration,
    FrameDetectionRecord,
    InteractionEvent,
    ProgressState,
    SessionMetadata,
    VideoMetadata,
    utc_now_iso,
)
from app.tracking.bull_tracker import BullTracker
from app.tracking.tamer_tracker import TamerTracker
from app.utils.logging_utils import logger
from app.video.overlay_renderer import render_overlays
from app.video.video_reader import compute_frame_histogram, is_shot_change, iter_video_frames
from app.video.video_writer import AnnotatedVideoWriter


def resolve_preset_params(config: AnalysisConfiguration) -> Dict[str, Any]:
    """
    Resolve explicit inference sampling and resolution parameters.
    Fast preset uses a 320px ONNX scout @ 2.0 FPS when idle, upgrading dynamically to 416px @ 3.5 FPS
    during active bull/clash windows + Stage-2 RF-DETR ONNX so 20-min MP4s finish in <=5 min on CPU.
    """
    if config.preset == "fast":
        imgsz = min(config.processing_resolution, 416)
        target_fps = min(config.inference_fps, 1.25)
        clash_fps = 2.5
        scout_imgsz = 320
    elif config.preset == "detailed":
        imgsz = max(config.processing_resolution, 640)
        target_fps = max(config.inference_fps, 6.0)
        clash_fps = max(target_fps, 6.0)
        scout_imgsz = imgsz
    else:
        imgsz = min(config.processing_resolution, 480)
        target_fps = min(config.inference_fps, 3.0)
        clash_fps = max(target_fps, 4.0)
        scout_imgsz = imgsz
    return {
        "imgsz": int(imgsz),
        "target_fps": float(target_fps),
        "clash_fps": float(clash_fps),
        "scout_imgsz": int(scout_imgsz),
    }


def _any_person_near_bull(bull_dets, person_dets, frame_w: int, frame_h: int) -> bool:
    """Quick spatial check so pose estimation is skipped unless a person is close to a bull."""
    if not bull_dets or not person_dets:
        return False
    diag = math.hypot(frame_w, frame_h)
    max_gap = max(35.0, diag * 0.045)
    for b in bull_dets:
        bx1, by1, bx2, by2 = b.bbox
        for p in person_dets:
            px1, py1, px2, py2 = p.bbox
            dx = max(bx1 - px2, px1 - bx2, 0.0)
            dy = max(by1 - py2, py1 - by2, 0.0)
            if math.hypot(dx, dy) <= max_gap:
                return True
    return False


def _has_tight_tamer_bull_contact(bull_dets, person_dets, poses) -> bool:
    """
    Strict trigger for running expensive RF-DETR-Large on CPU:
    True only when a visible pose wrist reaches/touches a bull bbox OR a person deeply
    embraces the bull's upper body/hump. Prevents wasting RF-DETR on non-touching passersby.
    """
    if not bull_dets:
        return False
    for b in bull_dets:
        bx1, by1, bx2, by2 = b.bbox
        b_diag = math.hypot(bx2 - bx1, by2 - by1)
        wrist_pad = max(20.0, b_diag * 0.04)
        for pose in poses:
            for kp in (pose.left_wrist, pose.right_wrist):
                if kp is None:
                    continue
                if (
                    bx1 - wrist_pad <= kp.x <= bx2 + wrist_pad
                    and by1 - wrist_pad <= kp.y <= by2 + wrist_pad
                ):
                    return True
        for p in person_dets:
            is_embrace, _ = _is_upper_body_hump_embrace(b.bbox, p.bbox, [])
            if is_embrace:
                return True
    return False


def _rescue_active_bull_quadrupeds(
    bull_dets: List[ObjectDetection],
    quadruped_fallbacks: List[ObjectDetection],
    bull_tracker: BullTracker,
    timestamp_seconds: float,
) -> List[ObjectDetection]:
    """
    Continue an already-established active bull track if YOLOv8 briefly misclassifies
    the tamer-occluded bull as horse/elephant/dog. Never initiates a new bull.
    """
    if not quadruped_fallbacks or not bull_tracker.registry:
        return bull_dets
    out = list(bull_dets)
    for track in bull_tracker.registry.values():
        if timestamp_seconds - track.last_seen_seconds > 3.0 or timestamp_seconds < track.last_seen_seconds:
            continue
        tb = track.bbox
        # Skip if an authentic cattle detection already overlaps this track
        if any(compute_iou(tb, bd.bbox) >= 0.15 for bd in out):
            continue
        t_cx, t_cy = (tb[0] + tb[2]) / 2.0, (tb[1] + tb[3]) / 2.0
        t_area = max(1.0, (tb[2] - tb[0]) * (tb[3] - tb[1]))
        t_diag = math.hypot(tb[2] - tb[0], tb[3] - tb[1])
        best_q: Optional[ObjectDetection] = None
        best_score = 0.0
        for q in quadruped_fallbacks:
            qb = q.bbox
            q_area = max(1.0, (qb[2] - qb[0]) * (qb[3] - qb[1]))
            area_ratio = q_area / t_area
            if not (0.35 <= area_ratio <= 2.4):
                continue
            iou = compute_iou(tb, qb)
            q_cx, q_cy = (qb[0] + qb[2]) / 2.0, (qb[1] + qb[3]) / 2.0
            dist = math.hypot(q_cx - t_cx, q_cy - t_cy)
            if iou >= 0.18 or dist <= max(60.0, t_diag * 0.45):
                score = iou + (1.0 - min(1.0, dist / max(1.0, t_diag))) * 0.5
                if score > best_score:
                    best_score = score
                    best_q = q
        if best_q is not None:
            out.append(
                ObjectDetection("bull", best_q.class_id, best_q.class_name, best_q.conf, best_q.bbox)
            )
    return out


def _pose_has_human_upper_body(pose: Any) -> bool:
    """Verify pose actually contains recognizable human upper-body/arm keypoints (rejects bull-face false positives)."""
    kpts = getattr(pose, "keypoints", None) or []
    arm_or_shoulder = sum(1 for idx in (5, 6, 7, 8, 9, 10) if idx < len(kpts) and kpts[idx].visible)
    head_or_hip = sum(1 for idx in (0, 1, 2, 11, 12) if idx < len(kpts) and kpts[idx].visible)
    return arm_or_shoulder >= 2 or (arm_or_shoulder >= 1 and head_or_hip >= 1)


def _merge_clinging_pose_persons(
    bull_dets: List[ObjectDetection],
    person_dets: List[ObjectDetection],
    poses: List[Any],
) -> List[ObjectDetection]:
    """Rescue occluded clinging tamers detected by Pose ROI while filtering bull-face hallucinations."""
    out: List[ObjectDetection] = []
    # Filter object-detector boxes that sit completely inside a bull box with no human pose evidence
    for p in person_dets:
        pa = max(1.0, (p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1]))
        heavily_inside_bull = False
        for b in bull_dets:
            ix1, iy1 = max(b.bbox[0], p.bbox[0]), max(b.bbox[1], p.bbox[1])
            ix2, iy2 = min(b.bbox[2], p.bbox[2]), min(b.bbox[3], p.bbox[3])
            if ix2 > ix1 and iy2 > iy1 and ((ix2 - ix1) * (iy2 - iy1)) / pa >= 0.72:
                heavily_inside_bull = True
                break
        if heavily_inside_bull and p.conf < 0.65:
            mp = match_pose_to_bbox(p.bbox, poses, min_iou=0.20) if poses else None
            if not mp or not _pose_has_human_upper_body(mp):
                continue
        out.append(p)

    if not bull_dets or not poses:
        return out

    for pose in poses:
        if pose.conf < 0.25 or not _pose_has_human_upper_body(pose):
            continue
        overlaps_bull = any(
            min(b.bbox[2], pose.bbox[2]) > max(b.bbox[0], pose.bbox[0])
            and min(b.bbox[3], pose.bbox[3]) > max(b.bbox[1], pose.bbox[1])
            for b in bull_dets
        )
        if not overlaps_bull:
            continue
        if any(compute_iou(p.bbox, pose.bbox) >= 0.20 for p in out):
            continue
        out.append(ObjectDetection("person", 0, "person", float(pose.conf), pose.bbox))
    return out


class FrameProcessor:
    """Executes offline analysis on a single session in a background worker thread."""

    def __init__(
        self,
        session: SessionMetadata,
        video: VideoMetadata,
        config: AnalysisConfiguration,
        repo: LocalRepository,
        model_manager: ModelManager,
        progress_callback: Optional[Callable[[ProgressState], None]] = None,
    ) -> None:
        self.session = session
        self.video = video
        self.config = config
        self.repo = repo
        self.model_manager = model_manager
        self.progress_callback = progress_callback

        self.pause_event = threading.Event()
        self.pause_event.set()  # Set = not paused
        self.cancel_event = threading.Event()

    def request_pause(self) -> None:
        self.pause_event.clear()

    def request_resume(self) -> None:
        self.pause_event.set()

    def request_cancel(self) -> None:
        self.cancel_event.set()
        self.pause_event.set()  # Unblock if paused so worker can exit cleanly

    def _emit_progress(self, progress: ProgressState) -> None:
        self.repo.save_progress(progress)
        if self.progress_callback:
            try:
                self.progress_callback(progress)
            except Exception:
                pass

    def run(self) -> None:
        sid = self.session.session_id
        sdir = self.repo.session_path(sid)
        screenshots_dir = sdir / "screenshots"
        video_path = Path(self.video.file_path)

        preset_params = resolve_preset_params(self.config)
        imgsz = preset_params["imgsz"]
        target_fps = preset_params["target_fps"]

        device = self.model_manager.resolve_device(self.config.device)

        progress = ProgressState(
            session_id=sid,
            status="running",
            stage="loading_models",
            total_frames=max(1, self.video.total_frames),
            processed_frames=0,
            progress_percent=0.0,
            device_used=device,
        )
        self.session.status = "running"
        self.session.error_message = None
        self.repo.update_session(self.session)
        self._emit_progress(progress)

        try:
            obj_detector = ObjectDetector(self.model_manager, self.config.object_model_name)
            pose_detector = PoseDetector(self.model_manager, self.config.pose_model_name)
            anat_detector = AnatomyDetector(self.model_manager, self.config.anatomy_model_name)
            foul_model = self.model_manager.load_model("foul", self.config.foul_model_name)
            breed_classifier = self.model_manager.load_model("breed")
            foul_is_shared_rfdetr = bool(getattr(foul_model, "is_rfdetr", False))
            foul_available = (foul_model is not None and not foul_is_shared_rfdetr) or anat_detector.has_foul_classes

            if not obj_detector.is_available:
                raise RuntimeError(
                    f"Primary object detection model '{self.config.object_model_name}' could not be loaded."
                )

            models_used = [self.config.object_model_name]
            if pose_detector.is_available:
                models_used.append(self.config.pose_model_name)
            if anat_detector.is_available:
                models_used.append(self.config.anatomy_model_name)
            if foul_available:
                models_used.append(self.config.foul_model_name)
            if breed_classifier is not None and getattr(breed_classifier, "is_available", False):
                models_used.extend(["dinov2_encoder.onnx", "breed_classifier.onnx"])

            self.session.models_used = models_used
            self.session.anatomy_available = anat_detector.is_available
            self.repo.update_session(self.session)

            src_fps = max(1.0, self.video.fps)
            is_short_clip = 0.0 < self.video.duration_seconds <= 120.0
            eff_target_fps = max(target_fps, 3.0) if is_short_clip else target_fps
            sample_stride = max(1, int(round(src_fps / min(src_fps, eff_target_fps))))
            clash_fps = float(preset_params.get("clash_fps", max(eff_target_fps, 4.0)))
            if is_short_clip:
                clash_fps = max(clash_fps, 4.0)
            clash_stride = max(1, min(sample_stride, int(round(src_fps / min(src_fps, clash_fps)))))
            effective_fps = src_fps / float(sample_stride)
            low_fps_mode = effective_fps <= 6.5

            bull_tracker = BullTracker(
                tracker_type=self.config.tracker,
                screenshots_dir=screenshots_dir,
                track_buffer=max(20, int(max(effective_fps, 4.0) * 8)),
            )
            tamer_tracker = TamerTracker(
                tracker_type=self.config.tracker,
                track_buffer=max(16, int(max(effective_fps, 4.0) * 5)),
            )
            arena_analyzer = ArenaAnalyzer(
                self.config.arena, self.video.width, self.video.height
            )
            trajectory_tracker = BullTrajectoryTracker(self.video.width, self.video.height)
            interaction_analyzer = InteractionAnalyzer(
                session_id=sid,
                screenshots_dir=screenshots_dir,
                arena_analyzer=arena_analyzer,
                anatomy_available=anat_detector.is_available,
                min_sustained_frames=2 if low_fps_mode else 3,
                max_gap_frames=max(4, int(round(max(effective_fps, 4.0) * 1.5))),
            )

            annotated_path: Optional[Path] = None
            video_writer: Optional[AnnotatedVideoWriter] = None
            max_out_w = 640 if self.config.preset == "fast" else 1280
            out_w, out_h = self.video.width, self.video.height
            if out_w > max_out_w:
                scale = float(max_out_w) / float(out_w)
                out_w = max_out_w
                out_h = max(2, int(round(out_h * scale)) & ~1)
            foul_detections_count = 0
            if self.config.generate_annotated_video:
                annotated_path = settings.processed_dir / f"{sid}_annotated.mp4"
                video_writer = AnnotatedVideoWriter(
                    annotated_path, out_w, out_h, effective_fps
                )

            start_wall = time.monotonic()
            last_emit_wall = start_wall
            last_checkpoint_wall = start_wall
            prev_hist = None
            last_bulls: List[Dict[str, Any]] = []
            last_tamers: List[Dict[str, Any]] = []
            last_anatomies: List[Dict[str, Any]] = []
            last_active_interactions: List[Dict[str, Any]] = []
            recent_events_cache: List[Dict[str, Any]] = []
            processed_count = 0

            progress.stage = "analyzing_video"
            self._emit_progress(progress)

            last_clash_ts = -10.0
            last_bull_seen_ts = -10.0
            last_anat_ts = -10.0
            scout_imgsz = int(preset_params.get("scout_imgsz", imgsz))
            use_scout = (
                self.config.preset == "fast"
                and not is_short_clip
                and device == "cpu"
                and scout_imgsz < imgsz
            )
            cached_anat_dets: List[Any] = []
            current_ts = 0.0
            defer_rfdetr = (
                self.config.preset == "fast"
                and not is_short_clip
                and anat_detector.is_available
                and anat_detector.is_rfdetr
                and device == "cpu"
            )
            episode_snapshots: Dict[str, Dict[str, Any]] = {}

            def _next_step() -> int:
                if (current_ts - last_clash_ts) <= 1.2:
                    return clash_stride
                return sample_stride

            try:
                for frame_idx, ts, frame in iter_video_frames(
                    video_path,
                    stride=sample_stride,
                    step_fn=_next_step,
                    fast_skip=(self.config.preset == "fast"),
                ):
                    current_ts = ts
                    if self.cancel_event.is_set():
                        break

                    # Pause handling
                    if not self.pause_event.is_set():
                        progress.status = "paused"
                        progress.stage = "paused"
                        self.session.status = "paused"
                        self.repo.update_session(self.session)
                        self._emit_progress(progress)
                        while not self.pause_event.is_set():
                            if self.cancel_event.is_set():
                                break
                            time.sleep(0.25)
                        if self.cancel_event.is_set():
                            break
                        progress.status = "running"
                        progress.stage = "analyzing_video"
                        self.session.status = "running"
                        self.repo.update_session(self.session)

                    # Shot-change detection
                    curr_hist = compute_frame_histogram(frame)
                    if is_shot_change(prev_hist, curr_hist):
                        logger.info("Session %s: shot change detected at frame %d (t=%.2fs)", sid, frame_idx, ts)
                        bull_tracker.reset_on_shot_change()
                        tamer_tracker.reset_on_shot_change()
                        arena_analyzer.reset_centroids()
                    prev_hist = curr_hist

                    # In Fast preset, scout idle frames at 320px ORT (~55ms) and upgrade to 416px when any bull/quadruped appears
                    if use_scout and (ts - last_bull_seen_ts) > 1.5:
                        s_bulls, s_persons, s_quads, used_device = obj_detector.detect_with_fallbacks(
                            frame,
                            conf=self.config.object_conf,
                            imgsz=scout_imgsz,
                            device=device,
                            logo_exclusions=self.config.arena.logo_exclusions,
                        )
                        device = used_device
                        if s_bulls or s_quads:
                            last_bull_seen_ts = ts
                            bull_dets, person_dets, quadruped_fallbacks, used_device = obj_detector.detect_with_fallbacks(
                                frame,
                                conf=self.config.object_conf,
                                imgsz=imgsz,
                                device=device,
                                logo_exclusions=self.config.arena.logo_exclusions,
                            )
                            device = used_device
                        else:
                            bull_dets, person_dets, quadruped_fallbacks = s_bulls, s_persons, s_quads
                    else:
                        bull_dets, person_dets, quadruped_fallbacks, used_device = obj_detector.detect_with_fallbacks(
                            frame,
                            conf=self.config.object_conf,
                            imgsz=imgsz,
                            device=device,
                            logo_exclusions=self.config.arena.logo_exclusions,
                        )
                        device = used_device
                        if bull_dets or quadruped_fallbacks:
                            last_bull_seen_ts = ts
                    bull_dets = _rescue_active_bull_quadrupeds(
                        bull_dets, quadruped_fallbacks, bull_tracker, ts
                    )

                    # Conditional Pose Inference: in Fast preset, run 320px cropped pose ONLY on the
                    # expanded union ROI around active bull(s) when a nearby person exists (or active hold).
                    fh_frame, fw_frame = frame.shape[:2]
                    has_nearby = _any_person_near_bull(bull_dets, person_dets, fw_frame, fh_frame)
                    if has_nearby or len(interaction_analyzer._active) > 0:
                        last_clash_ts = ts
                    run_pose = (
                        self.config.preset == "detailed"
                        or (has_nearby and bool(bull_dets))
                        or (bool(bull_dets) and (ts - last_clash_ts) <= 1.2)
                    )
                    if run_pose:
                        if self.config.preset == "fast" and bull_dets:
                            ux1 = min(d.bbox[0] for d in bull_dets)
                            uy1 = min(d.bbox[1] for d in bull_dets)
                            ux2 = max(d.bbox[2] for d in bull_dets)
                            uy2 = max(d.bbox[3] for d in bull_dets)
                            uw, uh = ux2 - ux1, uy2 - uy1
                            roi = (
                                max(0, int(ux1 - 0.55 * uw)),
                                max(0, int(uy1 - 0.55 * uh)),
                                min(fw_frame, int(ux2 + 0.55 * uw)),
                                min(fh_frame, int(uy2 + 0.55 * uh)),
                            )
                            poses, used_device = pose_detector.detect_in_roi(
                                frame,
                                roi_bbox=roi,
                                conf=min(0.30, self.config.pose_conf),
                                keypoint_conf=min(0.28, self.config.pose_conf),
                                imgsz=320,
                                device=device,
                            )
                        else:
                            poses, used_device = pose_detector.detect(
                                frame,
                                conf=self.config.pose_conf,
                                keypoint_conf=self.config.pose_conf,
                                imgsz=imgsz,
                                device=device,
                            )
                        device = used_device
                        person_dets = _merge_clinging_pose_persons(bull_dets, person_dets, poses)
                    else:
                        poses = []

                    has_active_contact = any(
                        p.event_type
                        in ("possible_anatomical_contact", "general_bull_contact", "sustained_apparent_contact")
                        for p in interaction_analyzer._active.values()
                    )
                    has_tight_contact = (
                        _has_tight_tamer_bull_contact(bull_dets, person_dets, poses)
                        or has_active_contact
                    )
                    if (
                        not defer_rfdetr
                        and bull_dets
                        and anat_detector.is_available
                        and (has_tight_contact or (is_short_clip and has_nearby))
                    ):
                        # On CPU with RF-DETR-Large, run inside expanded bull union ROI
                        anat_cache_interval = (
                            0.0 if self.config.preset == "detailed"
                            else (0.55 if is_short_clip else (1.60 if self.config.preset == "fast" else 0.50))
                        )
                        run_anat_now = (
                            (not anat_detector.is_rfdetr)
                            or self.config.preset == "detailed"
                            or (ts - last_anat_ts) >= anat_cache_interval
                            or not cached_anat_dets
                        )
                        if run_anat_now:
                            ux1 = min(d.bbox[0] for d in bull_dets)
                            uy1 = min(d.bbox[1] for d in bull_dets)
                            ux2 = max(d.bbox[2] for d in bull_dets)
                            uy2 = max(d.bbox[3] for d in bull_dets)
                            uw, uh = ux2 - ux1, uy2 - uy1
                            anat_roi = (
                                max(0, int(ux1 - 0.35 * uw)),
                                max(0, int(uy1 - 0.30 * uh)),
                                min(fw_frame, int(ux2 + 0.35 * uw)),
                                min(fh_frame, int(uy2 + 0.30 * uh)),
                            )
                            anat_dets, used_device = anat_detector.detect_in_roi(
                                frame,
                                roi_bbox=anat_roi,
                                conf=min(0.25, self.config.anatomy_conf),
                                imgsz=imgsz,
                                device=device,
                            )
                            device = used_device
                            cached_anat_dets = anat_dets
                            last_anat_ts = ts
                        else:
                            anat_dets = cached_anat_dets
                    else:
                        anat_dets = []
                        if not bull_dets:
                            cached_anat_dets = []

                    if bull_dets and foul_model is not None and not foul_is_shared_rfdetr:
                        foul_res, used_device = self.model_manager.predict_with_oom_fallback(
                            foul_model,
                            frame,
                            conf=self.config.foul_conf,
                            imgsz=imgsz,
                            device=device,
                        )
                        device = used_device
                        if foul_res and foul_res[0].boxes is not None:
                            foul_boxes_xyxy = [
                                tuple(float(v) for v in b)
                                for b in foul_res[0].boxes.xyxy.cpu().numpy()
                            ]
                            foul_detections_count += len(foul_boxes_xyxy)
                            trajectory_tracker.record_foul_detections(
                                foul_boxes_xyxy, last_bulls, last_tamers
                            )

                    tracked_bulls = bull_tracker.update_bulls(bull_dets, frame, frame_idx, ts)
                    tracked_tamers = tamer_tracker.update_tamers(
                        person_dets, self.config.arena, frame, frame_idx, ts
                    )

                    last_bulls = [
                        {
                            "bull_id": b.session_scoped_id,
                            "bbox": list(b.bbox),
                            "conf": round(b.conf, 3),
                        }
                        for b in tracked_bulls
                    ]

                    last_tamers = []
                    for t in tracked_tamers:
                        matched_pose = match_pose_to_bbox(t.bbox, poses) if poses else None
                        kpts_dict = (
                            [
                                {
                                    "index": kp.index,
                                    "name": kp.name,
                                    "x": round(kp.x, 1),
                                    "y": round(kp.y, 1),
                                    "conf": kp.conf,
                                    "visible": kp.visible,
                                }
                                for kp in matched_pose.keypoints
                            ]
                            if matched_pose
                            else []
                        )
                        last_tamers.append(
                            {
                                "tamer_id": t.session_scoped_id,
                                "bbox": list(t.bbox),
                                "conf": round(t.conf, 3),
                                "keypoints": kpts_dict,
                            }
                        )

                    associate_anatomy_to_bulls(anat_dets, last_bulls)
                    last_anatomies = [
                        {
                            "label": a.label,
                            "raw_class_name": a.raw_class_name,
                            "conf": round(a.conf, 3),
                            "bbox": list(a.bbox),
                            "bull_id": a.bull_id,
                        }
                        for a in anat_dets
                    ]

                    arena_analyzer.update_bull_positions(last_bulls, ts)
                    trajectory_tracker.record_frame(last_bulls, last_tamers, self.config.arena, ts)

                    active_overlay, finalized_events = interaction_analyzer.step(
                        frame, frame_idx, ts, last_bulls, last_tamers, last_anatomies
                    )
                    last_active_interactions = active_overlay

                    if defer_rfdetr and active_overlay:
                        bull_map = {b["bull_id"]: tuple(float(v) for v in b["bbox"]) for b in last_bulls}
                        tamer_map = {t["tamer_id"]: tuple(float(v) for v in t["bbox"]) for t in last_tamers}
                        for ov in active_overlay:
                            eid = ov["event_id"]
                            bid = ov["bull_id"]
                            bb = bull_map.get(bid)
                            if bb is None:
                                continue
                            tb = tamer_map.get(ov["tamer_id"])
                            wp = ov.get("wrist_point")
                            pair = next(
                                (p for p in interaction_analyzer._active.values() if p.event_id == eid),
                                None,
                            )
                            b_diag = math.hypot(bb[2] - bb[0], bb[3] - bb[1])
                            min_d = min(pair.distances_px) if (pair and pair.distances_px) else 999.0
                            is_cand = (
                                ov["event_type"] != "person_near_bull"
                                or min_d <= max(14.0, b_diag * 0.025)
                            )
                            if not is_cand:
                                continue
                            bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                            aroi = (
                                max(0, int(bb[0] - 0.35 * bw)),
                                max(0, int(bb[1] - 0.30 * bh)),
                                min(fw_frame, int(bb[2] + 0.35 * bw)),
                                min(fh_frame, int(bb[3] + 0.30 * bh)),
                            )
                            snap_entry = {
                                "ts": float(ts),
                                "ev_type": ov["event_type"],
                                "bull_bbox": bb,
                                "tamer_bbox": tb,
                                "wrist_point": (float(wp[0]), float(wp[1])) if wp else None,
                                "roi": aroi,
                                "cframes": pair.contact_frames if pair else 0,
                            }
                            prev = episode_snapshots.get(eid)
                            if prev is None:
                                snap_entry["alt"] = None
                                episode_snapshots[eid] = snap_entry
                            elif prev["ev_type"] == "person_near_bull" and ov["event_type"] != "person_near_bull":
                                snap_entry["alt"] = prev
                                episode_snapshots[eid] = snap_entry
                            else:
                                # Keep an alternate mid/late snapshot (>=1.0s after start) for sustained holds
                                if float(ts) - float(prev["ts"]) >= 1.0:
                                    prev["alt"] = snap_entry

                    for ev in finalized_events:
                        self.repo.save_interaction(sid, ev)
                        recent_events_cache.append(ev.model_dump())
                        if len(recent_events_cache) > 15:
                            recent_events_cache = recent_events_cache[-15:]

                    if self.config.save_frame_detections:
                        self.repo.append_frame_detection(
                            sid,
                            FrameDetectionRecord(
                                frame_index=frame_idx,
                                timestamp_seconds=round(ts, 3),
                                bulls=last_bulls,
                                tamers=last_tamers,
                                anatomies=last_anatomies,
                                active_interactions=last_active_interactions,
                            ),
                        )

                    if video_writer is not None:
                        annotated = render_overlays(
                            frame,
                            last_bulls,
                            last_tamers,
                            last_anatomies,
                            last_active_interactions,
                            self.config.arena,
                            self.config.overlays,
                            ts,
                        )
                        if annotated.shape[1] != out_w or annotated.shape[0] != out_h:
                            annotated = cv2.resize(annotated, (out_w, out_h), interpolation=cv2.INTER_AREA)
                        video_writer.write(annotated)

                    processed_count = min(max(1, self.video.total_frames), frame_idx + sample_stride)
                    now_wall = time.monotonic()

                    # Smooth ~1s wall-clock progress updates for responsive UI during long videos
                    if (now_wall - last_emit_wall) >= 1.0 or frame_idx + sample_stride >= self.video.total_frames:
                        last_emit_wall = now_wall
                        elapsed = max(0.001, now_wall - start_wall)
                        proc_fps = round(processed_count / elapsed, 2)
                        total_f = max(processed_count, self.video.total_frames)
                        pct = min(99.5, round((processed_count / total_f) * 100.0, 2))
                        rem_frames = max(0, total_f - processed_count)
                        eta = round(rem_frames / proc_fps, 1) if proc_fps > 0.05 else None

                        progress = ProgressState(
                            session_id=sid,
                            status="running",
                            stage="analyzing_video",
                            total_frames=total_f,
                            processed_frames=processed_count,
                            progress_percent=pct,
                            current_video_timestamp=round(ts, 2),
                            processing_fps=proc_fps,
                            elapsed_seconds=round(elapsed, 1),
                            estimated_remaining_seconds=eta,
                            device_used=device,
                            active_bulls=[b["bull_id"] for b in last_bulls],
                            active_tamers=[t["tamer_id"] for t in last_tamers],
                            recent_events=list(reversed(recent_events_cache[-8:])),
                            current_frame_stats={
                                "bull_count": len(last_bulls),
                                "tamer_count": len(last_tamers),
                                "anatomy_count": len(last_anatomies),
                                "active_interactions": len(last_active_interactions),
                                "unique_bulls_so_far": len(bull_tracker.registry),
                                "unique_tamers_so_far": len(tamer_tracker.registry),
                                "bull_entries_so_far": len(arena_analyzer.bull_entry_timestamps),
                            },
                        )
                        self._emit_progress(progress)

                    if (now_wall - last_checkpoint_wall) >= 8.0:
                        last_checkpoint_wall = now_wall
                        self.repo.save_checkpoint(
                            sid,
                            {
                                "frame_index": frame_idx,
                                "timestamp_seconds": round(ts, 3),
                                "unique_bulls": len(bull_tracker.registry),
                                "unique_tamers": len(tamer_tracker.registry),
                                "completed_events": len(interaction_analyzer.completed_events),
                            },
                        )
                        # Persist live intermediate analytics so UI displays partial results mid-run
                        partial_events = list(interaction_analyzer.completed_events)
                        p_summary, p_bulls, p_tamers = build_session_analytics(
                            session_id=sid,
                            bull_tracker=bull_tracker,
                            tamer_tracker=tamer_tracker,
                            arena_analyzer=arena_analyzer,
                            events=partial_events,
                            anatomy_available=anat_detector.is_available,
                            max_concurrent_observed=interaction_analyzer.max_concurrent_observed,
                            foul_available=foul_available,
                            foul_detections=foul_detections_count,
                        )
                        self.repo.save_bulls(sid, p_bulls)
                        self.repo.save_tamers(sid, p_tamers)
                        self.repo.save_summary(sid, p_summary)
            finally:
                if video_writer is not None:
                    video_writer.close()

            # Flush remaining active interactions
            flushed: List[InteractionEvent] = interaction_analyzer.flush_all()
            for ev in flushed:
                self.repo.save_interaction(sid, ev)

            # Always extract short evidence clips from the original exact-FPS source video
            # (annotated_video_path uses variable clash cadence and shifts clip timestamps)
            evidence_src = video_path

            # Build and persist final analytics + Stage-2 RF-DETR classification + per-event MP4 clips
            all_events = self.repo.get_all_events(sid)
            events_modified = False

            if defer_rfdetr and episode_snapshots and not self.cancel_event.is_set() and video_path.exists():
                reclass_targets: List[Tuple[InteractionEvent, Dict[str, Any]]] = []
                for ev in all_events:
                    if ev.review_status == "rejected":
                        continue
                    snap = episode_snapshots.get(ev.event_id)
                    if not snap:
                        continue
                    is_contact_ev = ev.event_type in (
                        "sustained_apparent_contact",
                        "general_bull_contact",
                        "possible_anatomical_contact",
                    )
                    is_tight_edge = (
                        ev.event_type == "person_near_bull"
                        and (ev.distance_pixels is not None and ev.distance_pixels <= 20.0)
                    )
                    if is_contact_ev or is_tight_edge:
                        reclass_targets.append((ev, snap))

                if reclass_targets:
                    cap_rf = cv2.VideoCapture(str(video_path))
                    if cap_rf.isOpened():
                        try:
                            rf_cache_ts: Optional[float] = None
                            rf_cache_bull_id: Optional[str] = None
                            rf_cache_frame: Optional[Any] = None
                            rf_cache_anats: List[Dict[str, Any]] = []
                            reclass_targets.sort(key=lambda pair: pair[1]["ts"])

                            def _eval_snap(ev_obj: InteractionEvent, s_dict: Dict[str, Any]) -> bool:
                                nonlocal rf_cache_ts, rf_cache_bull_id, rf_cache_frame, rf_cache_anats
                                snap_ts = float(s_dict["ts"])
                                if (
                                    rf_cache_ts is None
                                    or rf_cache_bull_id != ev_obj.bull_id
                                    or abs(snap_ts - rf_cache_ts) > 0.40
                                    or rf_cache_frame is None
                                ):
                                    cap_rf.set(cv2.CAP_PROP_POS_MSEC, max(0.0, snap_ts * 1000.0))
                                    ok_rf, rf_frame = cap_rf.read()
                                    if not ok_rf or rf_frame is None:
                                        return False
                                    anat_res, _ = anat_detector.detect_in_roi(
                                        rf_frame,
                                        roi_bbox=s_dict["roi"],
                                        conf=min(0.25, self.config.anatomy_conf),
                                        imgsz=imgsz,
                                        device=device,
                                    )
                                    associate_anatomy_to_bulls(
                                        anat_res,
                                        [{"bull_id": ev_obj.bull_id, "bbox": list(s_dict["bull_bbox"])}],
                                    )
                                    rf_cache_anats = [
                                        {
                                            "label": a.label,
                                            "raw_class_name": a.raw_class_name,
                                            "conf": round(a.conf, 3),
                                            "bbox": list(a.bbox),
                                            "bull_id": a.bull_id,
                                        }
                                        for a in anat_res
                                    ]
                                    rf_cache_ts = snap_ts
                                    rf_cache_bull_id = ev_obj.bull_id
                                    rf_cache_frame = rf_frame

                                return interaction_analyzer.reclassify_event_from_anatomies(
                                    ev_obj,
                                    rf_cache_frame,
                                    s_dict["bull_bbox"],
                                    s_dict["tamer_bbox"],
                                    s_dict["wrist_point"],
                                    rf_cache_anats,
                                )

                            for ev, snap in reclass_targets:
                                matched = _eval_snap(ev, snap)
                                if not matched and snap.get("alt") is not None:
                                    matched = _eval_snap(ev, snap["alt"])
                                if matched:
                                    events_modified = True
                        finally:
                            cap_rf.release()

            clips_extracted = extract_event_evidence_clips(
                all_events,
                evidence_src,
                sdir / "clips",
            )
            if clips_extracted > 0 or events_modified:
                self.repo.save_interactions_bulk(sid, all_events)
                recent_events_cache = [ev.model_dump() for ev in all_events[-15:]]

            bull_breeds: Dict[str, Tuple[Optional[str], Optional[float], Dict[str, float]]] = {}
            if (
                breed_classifier is not None
                and getattr(breed_classifier, "is_available", False)
                and not self.cancel_event.is_set()
            ):
                for bid, thumb_path in bull_tracker.thumbnails.items():
                    try:
                        b_name, b_conf, b_probs = breed_classifier.predict_image_path(Path(thumb_path))
                        if b_name is not None:
                            bull_breeds[bid] = (b_name, b_conf, b_probs)
                    except Exception as exc:
                        logger.warning("Breed classification failed for bull %s: %s", bid, exc)

            summary, bulls_list, tamers_list = build_session_analytics(
                session_id=sid,
                bull_tracker=bull_tracker,
                tamer_tracker=tamer_tracker,
                arena_analyzer=arena_analyzer,
                events=all_events,
                anatomy_available=anat_detector.is_available,
                max_concurrent_observed=interaction_analyzer.max_concurrent_observed,
                foul_available=foul_available,
                foul_detections=foul_detections_count,
                bull_breeds=bull_breeds,
            )

            self.repo.save_bulls(sid, bulls_list)
            self.repo.save_tamers(sid, tamers_list)
            self.repo.save_summary(sid, summary)

            winners_list = evaluate_session_winners(
                session_id=sid,
                bulls=bulls_list,
                events=all_events,
                trajectory_tracker=trajectory_tracker,
                arena_analyzer=arena_analyzer,
                anatomy_available=anat_detector.is_available,
                video_duration_seconds=self.video.duration_seconds,
                clips_dir=sdir / "clips",
                evidence_source_video=evidence_src,
            )
            self.repo.save_winners(sid, winners_list)

            final_status = "cancelled" if self.cancel_event.is_set() else "completed"
            self.session.status = final_status
            self.session.processed_frames = processed_count
            self.session.total_frames = max(processed_count, self.video.total_frames)
            self.session.completed_at = utc_now_iso()
            if annotated_path and annotated_path.exists():
                self.session.annotated_video_path = str(annotated_path)
            self.session.summary = summary
            self.repo.update_session(self.session)

            save_session_reports(
                sdir / "reports",
                self.session,
                summary,
                bulls_list,
                tamers_list,
                all_events,
                winners=winners_list,
            )

            elapsed = round(time.monotonic() - start_wall, 1)
            final_progress = ProgressState(
                session_id=sid,
                status=final_status,
                stage=final_status,
                total_frames=self.session.total_frames,
                processed_frames=processed_count,
                progress_percent=100.0 if final_status == "completed" else round((processed_count / max(1, self.session.total_frames)) * 100.0, 2),
                current_video_timestamp=self.video.duration_seconds,
                processing_fps=round(processed_count / max(0.01, elapsed), 2),
                elapsed_seconds=elapsed,
                estimated_remaining_seconds=0.0,
                device_used=device,
                active_bulls=[],
                active_tamers=[],
                recent_events=list(reversed(recent_events_cache[-8:])),
                current_frame_stats={
                    "unique_bulls_so_far": summary.unique_bulls,
                    "unique_tamers_so_far": summary.unique_tamers,
                    "bull_entries_so_far": summary.bull_entry_count,
                    "total_events": summary.interaction_events,
                },
            )
            self._emit_progress(final_progress)
            logger.info("Session %s finished with status=%s in %.1fs", sid, final_status, elapsed)

        except Exception as exc:
            logger.exception("Processing error in session %s: %s", sid, exc)
            self.session.status = "failed"
            self.session.error_message = str(exc)
            self.repo.update_session(self.session)
            err_prog = ProgressState(
                session_id=sid,
                status="failed",
                stage="failed",
                total_frames=max(1, self.video.total_frames),
                processed_frames=self.session.processed_frames,
                progress_percent=progress.progress_percent,
                device_used=device,
                error_message=str(exc),
            )
            self._emit_progress(err_prog)
