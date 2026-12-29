"""Export session analytics to CSV, Excel (.xlsx), and JSON reports."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import List, Optional

import pandas as pd

from app.schemas.models import (
    BullRecord,
    InteractionEvent,
    SessionMetadata,
    SessionSummary,
    TamerRecord,
    WinnerAnalysisResult,
)
from app.services.highlight_publisher import HighlightPublisher


def export_threshold_analysis_csv_bytes(
    session: SessionMetadata,
    events: List[InteractionEvent],
) -> bytes:
    """Export flat event-level CSV for auto-publish threshold & foul analysis per video."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    headers = [
        "video_id",
        "video_name",
        "session_id",
        "total_frames",
        "fps",
        "video_duration_seconds",
        "event_id",
        "bull_id",
        "tamer_id",
        "anatomical_region",
        "event_type",
        "action_label",
        "wrist",
        "start_seconds",
        "end_seconds",
        "event_duration_seconds",
        "frame_index",
        "end_frame_index",
        "final_confidence",
        "frame_confidences",
        "is_confirmed_foul",
        "event_classification",
        "safety_review_flag",
        "safety_reason",
        "review_status",
        "publish_decision",
        "decision_at_0_50",
        "decision_at_0_60",
        "decision_at_0_70",
    ]
    writer.writerow(headers)

    pub_default = HighlightPublisher()
    pub_50 = HighlightPublisher(auto_publish_min_conf=0.50)
    pub_60 = HighlightPublisher(auto_publish_min_conf=0.60)
    pub_70 = HighlightPublisher(auto_publish_min_conf=0.70)

    if not events:
        writer.writerow([
            session.video_id,
            session.video_name,
            session.session_id,
            session.total_frames,
            session.fps,
            session.duration_seconds,
            "", "", "", "", "", "", "", "", "", "", "", "", "", "",
            False, "no_events_detected", False, "", "", "ignore", "ignore", "ignore", "ignore",
        ])
        return buf.getvalue().encode("utf-8")

    for ev in events:
        is_foul = pub_default.is_foul_event(ev)
        if is_foul:
            classification = "confirmed_foul"
        elif ev.anatomical_region == "bull_hump":
            classification = "valid_hump_contact"
        else:
            classification = "other_interaction"

        dec_default, final_conf = pub_default.evaluate_decision(ev)
        dec_50, _ = pub_50.evaluate_decision(ev)
        dec_60, _ = pub_60.evaluate_decision(ev)
        dec_70, _ = pub_70.evaluate_decision(ev)
        frame_confs_str = ";".join(f"{c:.3f}" for c in (ev.frame_confidences or []))

        writer.writerow([
            session.video_id,
            session.video_name,
            session.session_id,
            session.total_frames,
            session.fps,
            session.duration_seconds,
            ev.event_id,
            ev.bull_id,
            ev.tamer_id,
            ev.anatomical_region or "",
            ev.event_type,
            ev.action_label or "",
            ev.wrist,
            ev.start_seconds,
            ev.end_seconds if ev.end_seconds is not None else "",
            ev.duration_seconds if ev.duration_seconds is not None else "",
            ev.frame_index,
            ev.end_frame_index if ev.end_frame_index is not None else "",
            final_conf,
            frame_confs_str,
            is_foul,
            classification,
            ev.safety_review_flag,
            ev.safety_reason or "",
            ev.review_status,
            dec_default,
            dec_50,
            dec_60,
            dec_70,
        ])

    return buf.getvalue().encode("utf-8")


def build_json_report(
    session: SessionMetadata,
    summary: SessionSummary,
    bulls: List[BullRecord],
    tamers: List[TamerRecord],
    events: List[InteractionEvent],
    winners: Optional[List[WinnerAnalysisResult]] = None,
) -> dict:
    safety_events = [e.model_dump() for e in events if e.safety_review_flag]
    return {
        "session": session.model_dump(),
        "summary": summary.model_dump(),
        "winner_analysis": [w.model_dump() for w in (winners or [])],
        "bulls": [b.model_dump() for b in bulls],
        "tamers": [t.model_dump() for t in tamers],
        "interactions": [e.model_dump() for e in events],
        "safety_observations": safety_events,
    }


def export_csv_bytes(
    session: SessionMetadata,
    summary: SessionSummary,
    bulls: List[BullRecord],
    tamers: List[TamerRecord],
    events: List[InteractionEvent],
    winners: Optional[List[WinnerAnalysisResult]] = None,
) -> bytes:
    """Export structured CSV containing summary, bull-wise, tamer-wise, and interaction rows."""
    buf = io.StringIO()
    writer = csv.writer(buf)

    writer.writerow(["SECTION", "JALLIKATTU AI SESSION SUMMARY"])
    writer.writerow(["Session ID", session.session_id])
    writer.writerow(["Video Name", session.video_name])
    writer.writerow(["Status", session.status])
    writer.writerow(["Duration (s)", session.duration_seconds])
    for k, v in summary.model_dump().items():
        if not isinstance(v, (list, dict)):
            writer.writerow([k, v])

    writer.writerow([])
    writer.writerow(["SECTION", "BULL-WISE ANALYTICS"])
    writer.writerow([
        "bull_id", "breed", "breed_confidence", "first_seen_seconds", "last_seen_seconds", "entry_timestamp",
        "exit_timestamp", "unique_tamer_count", "interaction_count",
        "hump_contacts", "horn_contacts", "tail_contacts", "hind_leg_contacts",
        "max_simultaneous_interactions", "total_interaction_duration_seconds",
        "avg_confidence", "review_flags", "review_status",
    ])
    for b in bulls:
        writer.writerow([
            b.bull_id, b.breed or "", b.breed_confidence if b.breed_confidence is not None else "",
            b.first_seen_seconds, b.last_seen_seconds, b.entry_timestamp,
            b.exit_timestamp, b.unique_tamer_count, b.interaction_count,
            b.hump_contacts, b.horn_contacts, b.tail_contacts, b.hind_leg_contacts,
            b.max_simultaneous_interactions, b.total_interaction_duration_seconds,
            b.avg_confidence, b.review_flags, b.review_status,
        ])

    writer.writerow([])
    writer.writerow(["SECTION", "TAMER-WISE ANALYTICS"])
    writer.writerow([
        "tamer_id", "first_seen_seconds", "last_seen_seconds", "associated_bull_ids",
        "interaction_count", "left_wrist_observations", "right_wrist_observations",
        "total_contact_duration_seconds", "uncertain_events", "safety_review_observations",
    ])
    for t in tamers:
        writer.writerow([
            t.tamer_id, t.first_seen_seconds, t.last_seen_seconds,
            ";".join(t.associated_bull_ids), t.interaction_count,
            t.left_wrist_observations, t.right_wrist_observations,
            t.total_contact_duration_seconds, t.uncertain_events,
            t.safety_review_observations,
        ])

    writer.writerow([])
    writer.writerow(["SECTION", "INTERACTION EVENTS"])
    writer.writerow([
        "event_id", "bull_id", "tamer_id", "event_type", "anatomical_region",
        "wrist", "start_seconds", "end_seconds", "duration_seconds",
        "confidence", "safety_review_flag", "safety_reason", "review_status",
    ])
    for ev in events:
        writer.writerow([
            ev.event_id, ev.bull_id, ev.tamer_id, ev.event_type, ev.anatomical_region,
            ev.wrist, ev.start_seconds, ev.end_seconds, ev.duration_seconds,
            ev.confidence, ev.safety_review_flag, ev.safety_reason, ev.review_status,
        ])

    if winners:
        writer.writerow([])
        writer.writerow(["SECTION", "PROVISIONAL JALLIKATTU WINNER ANALYSIS"])
        writer.writerow([
            "bull_id", "associated_tamer_id", "predicted_result", "provisional",
            "judge_verified_status", "observed_holding_duration_seconds",
            "distance_travelled_meters", "observed_bull_jump_count",
            "winning_criteria_satisfied", "rule_violations", "ai_confidence",
            "evidence_start_seconds", "evidence_end_seconds",
        ])
        for w in winners:
            writer.writerow([
                w.bull_id, w.associated_tamer_id or "", w.predicted_result, w.provisional,
                w.judge_verified_status, w.observed_holding_duration_seconds,
                w.distance_travelled_meters if w.distance_travelled_meters is not None else "Uncalibrated",
                w.observed_bull_jump_count,
                ";".join(w.winning_criteria_satisfied),
                ";".join(w.rule_violations),
                w.ai_confidence,
                w.evidence_start_seconds,
                w.evidence_end_seconds,
            ])

    return buf.getvalue().encode("utf-8")


def export_xlsx_bytes(
    session: SessionMetadata,
    summary: SessionSummary,
    bulls: List[BullRecord],
    tamers: List[TamerRecord],
    events: List[InteractionEvent],
    winners: Optional[List[WinnerAnalysisResult]] = None,
) -> bytes:
    """Export multi-sheet Excel workbook using pandas + openpyxl."""
    buf = io.BytesIO()
    summary_rows = [
        {"Metric": k, "Value": json.dumps(v) if isinstance(v, (list, dict)) else v}
        for k, v in {
            "session_id": session.session_id,
            "video_name": session.video_name,
            "status": session.status,
            "duration_seconds": session.duration_seconds,
            **summary.model_dump(),
        }.items()
    ]
    bull_rows = [b.model_dump() for b in bulls] or [{"info": "No bulls tracked"}]
    tamer_rows = [t.model_dump() for t in tamers] or [{"info": "No tamers tracked"}]
    event_rows = [e.model_dump() for e in events] or [{"info": "No interaction events"}]
    safety_rows = [e.model_dump() for e in events if e.safety_review_flag] or [
        {"info": "No safety review observations"}
    ]
    winner_rows = [w.model_dump() for w in (winners or [])] or [
        {"info": "No winner analysis records"}
    ]

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Summary", index=False)
        pd.DataFrame(winner_rows).to_excel(writer, sheet_name="Winner_Analysis", index=False)
        pd.DataFrame(bull_rows).to_excel(writer, sheet_name="Bulls", index=False)
        pd.DataFrame(tamer_rows).to_excel(writer, sheet_name="Tamers", index=False)
        pd.DataFrame(event_rows).to_excel(writer, sheet_name="Interactions", index=False)
        pd.DataFrame(safety_rows).to_excel(writer, sheet_name="Safety_Observations", index=False)

    buf.seek(0)
    return buf.read()


def save_session_reports(
    reports_dir: Path,
    session: SessionMetadata,
    summary: SessionSummary,
    bulls: List[BullRecord],
    tamers: List[TamerRecord],
    events: List[InteractionEvent],
    winners: Optional[List[WinnerAnalysisResult]] = None,
) -> None:
    """Persist JSON, CSV, and XLSX reports inside session reports directory."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_json = build_json_report(session, summary, bulls, tamers, events, winners=winners)
    (reports_dir / "report.json").write_text(
        json.dumps(report_json, indent=2, default=str), encoding="utf-8"
    )
    (reports_dir / "report.csv").write_bytes(
        export_csv_bytes(session, summary, bulls, tamers, events, winners=winners)
    )
    (reports_dir / "report.xlsx").write_bytes(
        export_xlsx_bytes(session, summary, bulls, tamers, events, winners=winners)
    )
