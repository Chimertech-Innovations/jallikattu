"""Aggregates bull-wise, tamer-wise, and session-wide analytics from real tracked data."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from app.analytics.arena_analyzer import ArenaAnalyzer
from app.schemas.models import (
    BullRecord,
    InteractionEvent,
    PerformanceReport,
    SessionSummary,
    TamerRecord,
)
from app.tracking.bull_tracker import BullTracker
from app.tracking.tamer_tracker import TamerTracker


def build_session_analytics(
    session_id: str,
    bull_tracker: BullTracker,
    tamer_tracker: TamerTracker,
    arena_analyzer: ArenaAnalyzer,
    events: List[InteractionEvent],
    anatomy_available: bool,
    max_concurrent_observed: int,
    foul_available: bool = False,
    foul_detections: int = 0,
    bull_breeds: Optional[Dict[str, Tuple[Optional[str], Optional[float], Dict[str, float]]]] = None,
    performance_report: Optional[PerformanceReport] = None,
) -> Tuple[SessionSummary, List[BullRecord], List[TamerRecord]]:
    """Compute BullRecord[], TamerRecord[], and SessionSummary strictly from observed data."""
    bull_events_map: Dict[str, List[InteractionEvent]] = {}
    tamer_events_map: Dict[str, List[InteractionEvent]] = {}
    unique_pairs: Set[Tuple[str, str]] = set()

    for ev in events:
        bull_events_map.setdefault(ev.bull_id, []).append(ev)
        tamer_events_map.setdefault(ev.tamer_id, []).append(ev)
        if ev.event_type != "person_near_bull":
            unique_pairs.add((ev.bull_id, ev.tamer_id))

    bull_records: List[BullRecord] = []
    for bid, tracked in sorted(bull_tracker.registry.items()):
        bevs = bull_events_map.get(bid, [])
        contact_evs = [e for e in bevs if e.event_type != "person_near_bull"]
        unique_tamers = sorted({e.tamer_id for e in contact_evs})
        hump_c = sum(1 for e in contact_evs if e.anatomical_region == "bull_hump")
        horn_c = sum(1 for e in contact_evs if e.anatomical_region == "bull_horn")
        tail_c = sum(1 for e in contact_evs if e.anatomical_region == "bull_tail")
        hind_c = sum(1 for e in contact_evs if e.anatomical_region == "bull_hind_legs")
        gen_c = sum(1 for e in contact_evs if e.anatomical_region == "general_body")
        total_dur = round(sum((e.duration_seconds or 0.0) for e in contact_evs), 3)
        max_sim = max([e.concurrent_count for e in contact_evs], default=0)
        flags = sum(1 for e in bevs if e.safety_review_flag)
        rev_status = "uncertain" if any(e.review_status == "uncertain" for e in bevs) else "pending"
        breed_name, breed_conf, breed_probs = (
            (bull_breeds or {}).get(bid, (None, None, {}))
        )

        bull_records.append(
            BullRecord(
                bull_id=bid,
                session_id=session_id,
                first_seen_seconds=round(tracked.first_seen_seconds, 3),
                last_seen_seconds=round(tracked.last_seen_seconds, 3),
                entry_timestamp=arena_analyzer.bull_entry_timestamps.get(bid),
                exit_timestamp=arena_analyzer.bull_exit_timestamps.get(bid),
                unique_tamers=unique_tamers,
                unique_tamer_count=len(unique_tamers),
                interaction_count=len(contact_evs),
                hump_contacts=hump_c,
                horn_contacts=horn_c,
                tail_contacts=tail_c,
                hind_leg_contacts=hind_c,
                general_contacts=gen_c,
                max_simultaneous_interactions=max_sim,
                total_interaction_duration_seconds=total_dur,
                avg_confidence=round(tracked.avg_conf, 3),
                thumbnail_path=bull_tracker.thumbnails.get(bid),
                breed=breed_name,
                breed_confidence=breed_conf,
                breed_probabilities=breed_probs or None,
                review_flags=flags,
                review_status=rev_status,  # type: ignore[arg-type]
                possible_duplicate_of=tracked.possible_duplicate_of,
            )
        )

    tamer_records: List[TamerRecord] = []
    for tid, tracked in sorted(tamer_tracker.registry.items()):
        tevs = tamer_events_map.get(tid, [])
        contact_evs = [e for e in tevs if e.event_type != "person_near_bull"]
        bulls_assoc = sorted({e.bull_id for e in contact_evs})
        left_obs = sum(1 for e in tevs if e.wrist == "left")
        right_obs = sum(1 for e in tevs if e.wrist == "right")
        total_dur = round(sum((e.duration_seconds or 0.0) for e in contact_evs), 3)
        uncertain_c = sum(1 for e in tevs if e.event_type == "uncertain_interaction" or e.review_status == "uncertain")
        safety_c = sum(1 for e in tevs if e.safety_review_flag)

        tamer_records.append(
            TamerRecord(
                tamer_id=tid,
                session_id=session_id,
                first_seen_seconds=round(tracked.first_seen_seconds, 3),
                last_seen_seconds=round(tracked.last_seen_seconds, 3),
                associated_bull_ids=bulls_assoc,
                interaction_count=len(contact_evs),
                left_wrist_observations=left_obs,
                right_wrist_observations=right_obs,
                total_contact_duration_seconds=total_dur,
                uncertain_events=uncertain_c,
                safety_review_observations=safety_c,
                review_status="uncertain" if uncertain_c > 0 else "pending",
            )
        )

    contact_events = [e for e in events if e.event_type != "person_near_bull"]
    total_dur_all = round(sum((e.duration_seconds or 0.0) for e in contact_events), 3)
    avg_dur = round(total_dur_all / len(contact_events), 3) if contact_events else 0.0
    avg_tamers_per_bull = (
        round(sum(b.unique_tamer_count for b in bull_records) / len(bull_records), 2)
        if bull_records
        else 0.0
    )

    summary = SessionSummary(
        unique_bulls=len(bull_records),
        unique_tamers=len(tamer_records),
        bull_entry_count=len(arena_analyzer.bull_entry_timestamps),
        bull_exit_count=len(arena_analyzer.bull_exit_timestamps),
        interaction_events=len(events),
        unique_interaction_pairs=len(unique_pairs),
        avg_tamers_per_bull=avg_tamers_per_bull,
        max_concurrent_interactions=max_concurrent_observed,
        avg_interaction_duration_seconds=avg_dur,
        total_interaction_duration_seconds=total_dur_all,
        uncertain_events=sum(
            1 for e in events if e.event_type == "uncertain_interaction" or e.review_status == "uncertain"
        ),
        safety_review_flags=sum(1 for e in events if e.safety_review_flag),
        hump_contacts=sum(b.hump_contacts for b in bull_records),
        horn_contacts=sum(b.horn_contacts for b in bull_records),
        tail_contacts=sum(b.tail_contacts for b in bull_records),
        hind_leg_contacts=sum(b.hind_leg_contacts for b in bull_records),
        general_contacts=sum(b.general_contacts for b in bull_records),
        holding_actions=sum(
            1
            for e in events
            if e.action_label == "bull_holding"
            and e.anatomical_region not in ("bull_horn", "bull_tail", "bull_hind_legs")
        ),
        foul_detections=max(
            foul_detections,
            sum(
                1
                for e in contact_events
                if e.anatomical_region in ("bull_horn", "bull_tail", "bull_hind_legs")
            ),
        ),
        possible_duplicate_bull_ids=bull_tracker.duplicate_candidates,
        possible_duplicate_tamer_ids=tamer_tracker.duplicate_candidates,
        anatomy_available=anatomy_available,
        foul_available=foul_available,
        calibration_enabled=arena_analyzer.pixels_per_meter is not None,
        pixels_per_meter=arena_analyzer.pixels_per_meter,
        performance_report=performance_report,
    )

    return summary, bull_records, tamer_records


def build_charts_payload(
    duration_seconds: float,
    bulls: List[BullRecord],
    tamers: List[TamerRecord],
    events: List[InteractionEvent],
) -> Dict[str, Any]:
    """Build real time-series and distribution chart datasets from processed session data."""
    if not bulls and not tamers and not events:
        return {
            "has_data": False,
            "timeline": [],
            "bull_interaction_counts": [],
            "anatomical_distribution": [],
            "duration_distribution": [],
            "confidence_distribution": [],
        }

    bin_size = max(5.0, round(duration_seconds / 15.0, 1)) if duration_seconds > 0 else 10.0
    num_bins = max(1, int((duration_seconds or 10.0) // bin_size) + 1)
    num_bins = min(num_bins, 60)

    timeline = []
    for i in range(num_bins):
        t_start = round(i * bin_size, 1)
        t_end = round((i + 1) * bin_size, 1)
        entries_in_bin = sum(
            1
            for b in bulls
            if (b.entry_timestamp if b.entry_timestamp is not None else b.first_seen_seconds) >= t_start
            and (b.entry_timestamp if b.entry_timestamp is not None else b.first_seen_seconds) < t_end
        )
        tamers_active = sum(
            1 for t in tamers if t.first_seen_seconds < t_end and t.last_seen_seconds >= t_start
        )
        interactions_in_bin = sum(
            1 for e in events if t_start <= e.start_seconds < t_end
        )
        safety_in_bin = sum(
            1 for e in events if e.safety_review_flag and t_start <= e.start_seconds < t_end
        )
        timeline.append(
            {
                "bucket": f"{int(t_start)}s",
                "t_start": t_start,
                "bull_entries": entries_in_bin,
                "active_tamers": tamers_active,
                "interactions": interactions_in_bin,
                "safety_flags": safety_in_bin,
            }
        )

    bull_counts = [
        {
            "bull_id": b.bull_id,
            "interactions": b.interaction_count,
            "unique_tamers": b.unique_tamer_count,
            "duration_seconds": b.total_interaction_duration_seconds,
        }
        for b in bulls
    ]

    anat_counts: Dict[str, int] = {}
    for ev in events:
        reg = ev.anatomical_region or "general_body"
        anat_counts[reg] = anat_counts.get(reg, 0) + 1
    anatomical_distribution = [
        {"region": k, "count": v} for k, v in anat_counts.items()
    ]

    dur_buckets = {"0-1s": 0, "1-3s": 0, "3-5s": 0, "5s+": 0}
    conf_buckets = {"0.0-0.4": 0, "0.4-0.6": 0, "0.6-0.8": 0, "0.8-1.0": 0}
    for ev in events:
        d = ev.duration_seconds or 0.0
        if d < 1.0:
            dur_buckets["0-1s"] += 1
        elif d < 3.0:
            dur_buckets["1-3s"] += 1
        elif d < 5.0:
            dur_buckets["3-5s"] += 1
        else:
            dur_buckets["5s+"] += 1

        c = ev.confidence or 0.0
        if c < 0.4:
            conf_buckets["0.0-0.4"] += 1
        elif c < 0.6:
            conf_buckets["0.4-0.6"] += 1
        elif c < 0.8:
            conf_buckets["0.6-0.8"] += 1
        else:
            conf_buckets["0.8-1.0"] += 1

    return {
        "has_data": True,
        "timeline": timeline,
        "bull_interaction_counts": bull_counts,
        "anatomical_distribution": anatomical_distribution,
        "duration_distribution": [{"range": k, "count": v} for k, v in dur_buckets.items()],
        "confidence_distribution": [{"range": k, "count": v} for k, v in conf_buckets.items()],
    }
