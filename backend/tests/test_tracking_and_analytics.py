"""Unit tests for tracking counts, arena crossings, interaction lifecycle, and exports."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import openpyxl

from app.analytics.arena_analyzer import ArenaAnalyzer
from app.analytics.event_counter import build_session_analytics
from app.analytics.interaction_analyzer import InteractionAnalyzer
from app.analytics.report_generator import export_csv_bytes, export_xlsx_bytes
from app.inference.object_detector import ObjectDetection
from app.schemas.models import (
    ArenaConfiguration,
    CalibrationConfig,
    LineRegion,
    Point2D,
    PolygonRegion,
    SessionMetadata,
)
from app.tracking.bull_tracker import BullTracker
from app.tracking.tamer_tracker import TamerTracker


def test_unique_tracking_and_spectator_exclusion():
    arena = ArenaConfiguration(
        arena_roi=PolygonRegion(
            id="roi",
            name="Arena",
            enabled=True,
            points=[
                Point2D(x=0.1, y=0.1),
                Point2D(x=0.9, y=0.1),
                Point2D(x=0.9, y=0.9),
                Point2D(x=0.1, y=0.9),
            ],
        ),
        spectator_exclusions=[
            PolygonRegion(
                id="spec",
                name="Stands",
                enabled=True,
                points=[
                    Point2D(x=0.0, y=0.0),
                    Point2D(x=0.3, y=0.0),
                    Point2D(x=0.3, y=0.3),
                    Point2D(x=0.0, y=0.3),
                ],
            )
        ],
    )
    frame = np.zeros((400, 600, 3), dtype=np.uint8)
    bull_tracker = BullTracker(tracker_type="bytetrack")
    tamer_tracker = TamerTracker(tracker_type="bytetrack")

    for fidx in range(5):
        ts = fidx * 0.1
        bulls = [ObjectDetection("bull", 19, "cow", 0.9, (200 + fidx * 5, 150, 320 + fidx * 5, 270))]
        # Person 1 inside arena, Person 2 inside spectator exclusion zone
        persons = [
            ObjectDetection("person", 0, "person", 0.9, (340 + fidx * 3, 170, 390 + fidx * 3, 290)),
            ObjectDetection("person", 0, "person", 0.9, (20, 20, 70, 100)),
        ]
        bull_tracker.update_bulls(bulls, frame, fidx, ts)
        tamer_tracker.update_tamers(persons, arena, frame, fidx, ts)

    assert list(bull_tracker.registry.keys()) == ["B-0001"]
    assert list(tamer_tracker.registry.keys()) == ["T-0001"]


def test_directional_entry_exit_counting_and_calibration():
    arena = ArenaConfiguration(
        entry_line=LineRegion(
            id="entry",
            name="Entry",
            enabled=True,
            start=Point2D(x=0.3, y=0.0),
            end=Point2D(x=0.3, y=1.0),
            direction="left_to_right",
        ),
        exit_line=LineRegion(
            id="exit",
            name="Exit",
            enabled=True,
            start=Point2D(x=0.7, y=0.0),
            end=Point2D(x=0.7, y=1.0),
            direction="left_to_right",
        ),
        calibration=CalibrationConfig(
            enabled=True,
            point_a=Point2D(x=0.0, y=0.5),
            point_b=Point2D(x=0.5, y=0.5),
            real_distance_meters=5.0,
        ),
    )
    analyzer = ArenaAnalyzer(arena, frame_width=1000, frame_height=500)
    assert analyzer.pixels_per_meter == 100.0
    assert analyzer.pixels_to_meters(250.0) == 2.5

    # Bull moves left -> right across x=300 and x=700
    positions = [100, 250, 350, 500, 650, 750]
    for i, cx in enumerate(positions):
        analyzer.update_bull_positions(
            [{"bull_id": "B-0001", "bbox": [cx - 30, 200, cx + 30, 300]}],
            timestamp_seconds=float(i),
        )

    assert analyzer.bull_entry_timestamps["B-0001"] == 2.0
    assert analyzer.bull_exit_timestamps["B-0001"] == 5.0


def test_interaction_lifecycle_safety_and_exports(tmp_path: Path):
    arena = ArenaConfiguration()
    aa = ArenaAnalyzer(arena, 640, 480)
    ia = InteractionAnalyzer(
        session_id="JLK-TEST-0001",
        screenshots_dir=tmp_path / "shots",
        arena_analyzer=aa,
        anatomy_available=True,
        min_sustained_frames=3,
        max_gap_frames=1,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    bulls = [{"bull_id": "B-0001", "bbox": [200.0, 150.0, 400.0, 320.0], "conf": 0.9}]
    # 17 keypoints with visible left wrist (9) near bull_horn
    kpts = [{"index": i, "name": f"kp{i}", "x": 0.0, "y": 0.0, "conf": 0.0, "visible": False} for i in range(17)]
    kpts[9] = {"index": 9, "name": "left_wrist", "x": 215.0, "y": 175.0, "conf": 0.88, "visible": True}
    tamers = [{"tamer_id": "T-0001", "bbox": [170.0, 140.0, 240.0, 310.0], "conf": 0.86, "keypoints": kpts}]
    anatomies = [{"label": "bull_horn", "raw_class_name": "bull_horn", "conf": 0.85, "bbox": [205.0, 160.0, 240.0, 195.0], "bull_id": "B-0001"}]

    for fidx in range(4):
        ia.step(frame, fidx, fidx * 0.5, bulls, tamers, anatomies)
    events = ia.flush_all()

    assert len(events) == 1
    ev = events[0]
    assert ev.event_type == "sustained_apparent_contact"
    assert ev.anatomical_region == "bull_horn"
    assert ev.wrist == "left"
    assert ev.duration_seconds == 1.5
    assert ev.safety_review_flag is True
    assert ev.screenshot_path and Path(ev.screenshot_path).exists()

    bull_tracker = BullTracker()
    tamer_tracker = TamerTracker()
    bull_tracker.update_bulls(
        [ObjectDetection("bull", 19, "cow", 0.9, (200, 150, 400, 320))], frame, 0, 0.0
    )
    tamer_tracker.update_tamers(
        [ObjectDetection("person", 0, "person", 0.86, (170, 140, 240, 310))], arena, frame, 0, 0.0
    )
    summary, bull_recs, tamer_recs = build_session_analytics(
        "JLK-TEST-0001", bull_tracker, tamer_tracker, aa, events, True, ia.max_concurrent_observed
    )
    assert summary.unique_bulls == 1
    assert summary.horn_contacts == 1
    assert summary.safety_review_flags == 1

    sess = SessionMetadata(
        session_id="JLK-TEST-0001",
        video_id="VID-1",
        video_name="clip.mp4",
        status="completed",
        duration_seconds=2.0,
    )
    csv_bytes = export_csv_bytes(sess, summary, bull_recs, tamer_recs, events)
    assert b"EV-000001" in csv_bytes
    xlsx_bytes = export_xlsx_bytes(sess, summary, bull_recs, tamer_recs, events)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert set(["Summary", "Bulls", "Tamers", "Interactions", "Safety_Observations"]).issubset(
        set(wb.sheetnames)
    )
