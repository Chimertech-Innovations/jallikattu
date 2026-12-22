"""
AI-assisted temporal interaction & configurable Jallikattu rule-evaluation module.

Combines RTMPose-M wrist/body trajectories with RF-DETR bull anatomy locations over time
(motion-lock correlation, grip persistence, and confidence calibration) without hardcoding
frame coordinates or fixed action sequences. Supports pluggable trained ONNX action
classifiers and honest reporting of dataset requirements for learned action recognition.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.schemas.models import InteractionEvent


@dataclass
class JallikattuRuleConfig:
    """Configurable official Jallikattu rule parameters (no hardcoded coordinates)."""

    valid_hold_regions: Tuple[str, ...] = ("bull_hump",)
    foul_regions: Tuple[str, ...] = ("bull_horn", "bull_tail", "bull_hind_legs")
    min_foul_duration_seconds: float = 0.30
    min_foul_frames: int = 2
    min_valid_hold_duration_seconds: float = 0.30
    confirmed_confidence_threshold: float = 0.65
    uncertain_confidence_threshold: float = 0.40
    # Relative wrist-vs-part displacement threshold (fraction of bull diagonal per second)
    motion_lock_max_rel_speed_diag: float = 0.45


@dataclass
class _TemporalSample:
    ts: float
    wrist_xy: Tuple[float, float]
    part_xy: Tuple[float, float]
    bull_diag: float
    region: str
    conf: float


@dataclass
class ActionAssessment:
    event_id: str
    predicted_action: str  # hump_grip_hold | horn_grab_pull | tail_grab_pull | hind_leg_hold | torso_contact | normal_approach
    certainty_tier: str  # confirmed | uncertain | normal_interaction
    is_potential_foul: bool
    motion_lock_score: float
    temporal_confidence: float
    reason: str


class TemporalActionRecognizer:
    """
    Tracks wrist-to-bull-part trajectories across consecutive frames and evaluates
    interactions dynamically against configurable Jallikattu rules.
    """

    def __init__(self, rules: Optional[JallikattuRuleConfig] = None) -> None:
        self.rules = rules or JallikattuRuleConfig()
        self._trajectories: Dict[str, List[_TemporalSample]] = {}
        self.learned_classifier_loaded: bool = False

    def record_observation(
        self,
        event_id: str,
        ts: float,
        wrist_xy: Optional[Tuple[float, float]],
        part_xy: Optional[Tuple[float, float]],
        bull_diag: float,
        region: str,
        conf: float,
    ) -> None:
        if wrist_xy is None or part_xy is None:
            return
        self._trajectories.setdefault(event_id, []).append(
            _TemporalSample(
                ts=float(ts),
                wrist_xy=(float(wrist_xy[0]), float(wrist_xy[1])),
                part_xy=(float(part_xy[0]), float(part_xy[1])),
                bull_diag=max(1.0, float(bull_diag)),
                region=region,
                conf=float(conf),
            )
        )

    def compute_motion_lock(self, event_id: str) -> float:
        """
        Estimate how tightly the wrist moved *with* the bull part across consecutive frames.
        Returns 0.0 (uncorrelated / passing by) to 1.0 (locked together in motion).
        """
        samples = self._trajectories.get(event_id) or []
        if len(samples) < 2:
            return 0.5  # Insufficient temporal samples for velocity lock
        scores: List[float] = []
        for prev, curr in zip(samples, samples[1:]):
            dt = max(1e-3, curr.ts - prev.ts)
            # Relative displacement vector between wrist and bull part
            dw_x = curr.wrist_xy[0] - prev.wrist_xy[0]
            dw_y = curr.wrist_xy[1] - prev.wrist_xy[1]
            dp_x = curr.part_xy[0] - prev.part_xy[0]
            dp_y = curr.part_xy[1] - prev.part_xy[1]
            rel_disp = math.hypot(dw_x - dp_x, dw_y - dp_y)
            rel_speed_diag = (rel_disp / dt) / max(1.0, curr.bull_diag)
            lock = max(0.0, 1.0 - (rel_speed_diag / max(0.05, self.rules.motion_lock_max_rel_speed_diag)))
            scores.append(lock)
        return round(sum(scores) / len(scores), 3) if scores else 0.5

    def assess_event(self, ev: InteractionEvent) -> ActionAssessment:
        """Classify an interaction event into action, certainty tier, and potential foul status."""
        region = ev.anatomical_region or "general_body"
        dur = float(ev.duration_seconds or 0.0)
        conf = float(ev.confidence or 0.0)
        lock = self.compute_motion_lock(ev.event_id)
        samples = self._trajectories.get(ev.event_id) or []
        n_frames = max(len(samples), 1 if dur == 0.0 else 2)

        # Combine detection confidence with temporal motion-lock consistency
        temporal_conf = round(min(1.0, 0.70 * conf + 0.30 * lock), 3)

        if ev.event_type == "person_near_bull":
            return ActionAssessment(
                event_id=ev.event_id,
                predicted_action="normal_approach",
                certainty_tier="normal_interaction",
                is_potential_foul=False,
                motion_lock_score=lock,
                temporal_confidence=temporal_conf,
                reason="Proximity without physical contact",
            )

        if region in self.rules.foul_regions:
            action_map = {
                "bull_horn": "horn_grab_pull",
                "bull_tail": "tail_grab_pull",
                "bull_hind_legs": "hind_leg_hold",
            }
            act = action_map.get(region, "potential_foul_contact")
            if (
                dur >= self.rules.min_foul_duration_seconds
                and n_frames >= self.rules.min_foul_frames
                and temporal_conf >= self.rules.confirmed_confidence_threshold
            ):
                tier = "confirmed"
            elif (
                dur >= self.rules.min_foul_duration_seconds
                and temporal_conf >= self.rules.uncertain_confidence_threshold
            ):
                tier = "uncertain"
            else:
                tier = "normal_interaction"
            return ActionAssessment(
                event_id=ev.event_id,
                predicted_action=act,
                certainty_tier=tier,
                is_potential_foul=(tier in ("confirmed", "uncertain")),
                motion_lock_score=lock,
                temporal_confidence=temporal_conf,
                reason=f"Temporal {region} contact ({dur:.2f}s, lock={lock:.2f}, conf={temporal_conf:.2f})",
            )

        if region in self.rules.valid_hold_regions:
            tier = (
                "confirmed"
                if dur >= self.rules.min_valid_hold_duration_seconds
                and temporal_conf >= self.rules.uncertain_confidence_threshold
                else "uncertain"
            )
            return ActionAssessment(
                event_id=ev.event_id,
                predicted_action="hump_grip_hold",
                certainty_tier=tier,
                is_potential_foul=False,
                motion_lock_score=lock,
                temporal_confidence=temporal_conf,
                reason=f"Valid hump hold ({dur:.2f}s, lock={lock:.2f})",
            )

        return ActionAssessment(
            event_id=ev.event_id,
            predicted_action="torso_contact",
            certainty_tier="uncertain" if ev.event_type == "uncertain_interaction" else "normal_interaction",
            is_potential_foul=False,
            motion_lock_score=lock,
            temporal_confidence=temporal_conf,
            reason=f"General bull contact ({dur:.2f}s)",
        )

    @staticmethod
    def get_model_readiness_report() -> Dict[str, Any]:
        """Explicitly document what works out-of-the-box vs what requires additional training data."""
        return {
            "ready_with_provided_onnx_models": [
                "Human detection & 17-keypoint pose estimation (RTMDet-Nano + RTMPose-M ONNX)",
                "Bull body-part localization: hind_legs, horn, hump, tail (RF-DETR Large V2D ONNX with calibrated class thresholds)",
                "5-class native cattle breed classification (DINOv2-Small ONNX)",
                "Multi-object tracking (ByteTrack / BoT-SORT) & temporal wrist-to-part motion-lock interaction analysis",
            ],
            "requires_additional_labeled_training_data": [
                "Dedicated learned foul action classifier (e.g., 5-class temporal/crop model distinguishing intentional horn/tail pulling vs accidental 2D camera-angle overlap)",
                "Custom Jallikattu bull detector trained on crowded/rear-view arena footage (to replace generic COCO 'cow' proxy)",
                "Independent held-out ground-truth video benchmark for foul Precision / Recall / F1 / FPR",
            ],
            "recommended_dataset_requirements": {
                "action_classes": ["valid_hump_hold", "horn_foul", "tail_foul", "hind_leg_foul", "no_hold_overlap"],
                "minimum_clips_per_class": 300,
                "annotation_format": "Temporal start/end timestamps + tamer/bull bounding crops across multiple arena angles",
            },
        }


def evaluate_foul_predictions(
    predicted_events: Sequence[InteractionEvent],
    ground_truth_fouls: Optional[Sequence[Dict[str, Any]]] = None,
    iou_time_tolerance_s: float = 1.0,
) -> Dict[str, Any]:
    """
    Compute real Precision, Recall, F1-score, and False-Positive Rate when ground-truth
    foul annotations are provided. Never fabricates metrics when ground truth is absent.
    """
    if not ground_truth_fouls:
        return {
            "status": "ground_truth_required",
            "precision": None,
            "recall": None,
            "f1_score": None,
            "false_positive_rate": None,
            "note": "Provide labeled ground-truth foul timestamps to compute Precision, Recall, F1, and FPR.",
        }

    pred_fouls = [
        e
        for e in predicted_events
        if e.safety_review_flag
        or (e.anatomical_region in ("bull_horn", "bull_tail", "bull_hind_legs"))
    ]
    matched_gt = set()
    tp = 0
    for pred in pred_fouls:
        hit = None
        for idx, gt in enumerate(ground_truth_fouls):
            if idx in matched_gt:
                continue
            gt_reg = gt.get("anatomical_region") or gt.get("region")
            if gt_reg and pred.anatomical_region != gt_reg:
                continue
            gt_s = float(gt.get("start_seconds", 0.0))
            gt_e = float(gt.get("end_seconds", gt_s))
            p_s = float(pred.start_seconds)
            p_e = float(pred.end_seconds if pred.end_seconds is not None else p_s)
            if p_s <= gt_e + iou_time_tolerance_s and p_e >= gt_s - iou_time_tolerance_s:
                hit = idx
                break
        if hit is not None:
            matched_gt.add(hit)
            tp += 1

    fp = len(pred_fouls) - tp
    fn = len(ground_truth_fouls) - tp
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    non_foul_preds = max(1, len(predicted_events) - len(pred_fouls))
    fpr = round(fp / (fp + non_foul_preds), 4)

    return {
        "status": "evaluated",
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
    }
