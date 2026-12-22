"""Unit and API tests for Jallikattu Winner Analysis."""

from __future__ import annotations

from pathlib import Path

from app.analytics.arena_analyzer import ArenaAnalyzer
from app.analytics.winner_analyzer import (
    BullTrajectoryTracker,
    evaluate_session_winners,
)
from app.schemas.models import (
    AnalysisConfiguration,
    ArenaConfiguration,
    BullRecord,
    CalibrationConfig,
    InteractionEvent,
    LineRegion,
    Point2D,
    SessionMetadata,
    VideoMetadata,
)


def _make_bull(
    bull_id: str = "B-0001",
    first_s: float = 1.0,
    last_s: float = 40.0,
    avg_conf: float = 0.85,
) -> BullRecord:
    return BullRecord(
        bull_id=bull_id,
        session_id="JLK-TEST-WIN",
        first_seen_seconds=first_s,
        last_seen_seconds=last_s,
        avg_confidence=avg_conf,
    )


def _make_event(
    event_id: str,
    bull_id: str = "B-0001",
    tamer_id: str = "T-0001",
    start_s: float = 2.0,
    end_s: float = 10.0,
    event_type: str = "sustained_apparent_contact",
    anatomical_region: str = "bull_hump",
    action_label: str = "bull_holding",
    confidence: float = 0.82,
    review_status: str = "pending",
) -> InteractionEvent:
    return InteractionEvent(
        event_id=event_id,
        session_id="JLK-TEST-WIN",
        bull_id=bull_id,
        tamer_id=tamer_id,
        event_type=event_type,  # type: ignore[arg-type]
        anatomical_region=anatomical_region,  # type: ignore[arg-type]
        action_label=action_label,
        start_seconds=start_s,
        end_seconds=end_s,
        duration_seconds=round(max(0.0, end_s - start_s), 2),
        confidence=confidence,
        review_status=review_status,  # type: ignore[arg-type]
    )


def test_tamer_wins_by_30_second_hump_hold():
    arena = ArenaConfiguration()
    analyzer = ArenaAnalyzer(arena, 1280, 720)
    tracker = BullTrajectoryTracker(1280, 720)

    bull = _make_bull("B-0001", first_s=1.0, last_s=45.0)
    ev = _make_event(
        "EV-0001",
        bull_id="B-0001",
        tamer_id="T-0001",
        start_s=2.0,
        end_s=33.5,
        anatomical_region="bull_hump",
    )

    results = evaluate_session_winners(
        session_id="JLK-TEST-WIN",
        bulls=[bull],
        events=[ev],
        trajectory_tracker=tracker,
        arena_analyzer=analyzer,
        anatomy_available=True,
        video_duration_seconds=50.0,
    )

    assert len(results) == 1
    res = results[0]
    assert res.predicted_result == "Tamer Likely Won"
    assert res.associated_tamer_id == "T-0001"
    assert res.observed_holding_duration_seconds == 31.5
    assert "duration_30s" in res.winning_criteria_satisfied
    assert res.provisional is True
    assert res.uncertain is False
    assert res.distance_travelled_meters is None  # Uncalibrated -> never fabricated


def test_tamer_wins_by_15_meter_calibrated_hump_hold():
    arena = ArenaConfiguration(
        calibration=CalibrationConfig(
            enabled=True,
            point_a=Point2D(x=0.1, y=0.5),
            point_b=Point2D(x=0.2, y=0.5),  # 100 px at width 1000 => 10 px/m
            real_distance_meters=10.0,
        )
    )
    analyzer = ArenaAnalyzer(arena, 1000, 500)
    tracker = BullTrajectoryTracker(1000, 500)

    # Move bull 200 px horizontally between t=2.0 and t=6.0 -> 20.0 metres
    for step in range(9):
        t = 2.0 + step * 0.5
        x1 = 100.0 + step * 25.0
        tracker.record_frame(
            bulls=[{"bull_id": "B-0001", "bbox": (x1, 150.0, x1 + 120.0, 270.0)}],
            tamers=[],
            arena=arena,
            timestamp_seconds=t,
        )

    bull = _make_bull("B-0001", first_s=1.0, last_s=12.0)
    ev = _make_event(
        "EV-0001",
        start_s=2.0,
        end_s=6.0,
        anatomical_region="bull_hump",
    )

    results = evaluate_session_winners(
        session_id="JLK-TEST-WIN",
        bulls=[bull],
        events=[ev],
        trajectory_tracker=tracker,
        arena_analyzer=analyzer,
        anatomy_available=True,
        video_duration_seconds=15.0,
    )

    res = results[0]
    assert res.predicted_result == "Tamer Likely Won"
    assert res.distance_travelled_meters is not None
    assert res.distance_travelled_meters >= 15.0
    assert "distance_15m" in res.winning_criteria_satisfied
    assert res.uncertain is False


def test_tamer_wins_by_three_bull_jumps_during_hump_hold():
    arena = ArenaConfiguration()
    analyzer = ArenaAnalyzer(arena, 1280, 720)
    tracker = BullTrajectoryTracker(1280, 720)

    # Simulate 3 distinct vertical jumps between t=2.0s and t=11.0s (sampled at 4 FPS -> dt=0.25s)
    # Baseline top_y = 300, height = 160 (min_amp = max(14, 160*0.15) = 24px).
    # Jumps dip top_y down to 220 at t=3.5, t=6.5, t=9.5 (rise/fall ~80px)
    jump_centers = [3.5, 6.5, 9.5]
    for i in range(44):
        ts = 1.0 + i * 0.25
        top_y = 300.0
        for jc in jump_centers:
            if abs(ts - jc) <= 0.15:
                top_y = 210.0
            elif abs(ts - jc) <= 0.45:
                top_y = 245.0
        tracker.record_frame(
            bulls=[{"bull_id": "B-0001", "bbox": (400.0, top_y, 580.0, top_y + 160.0)}],
            tamers=[],
            arena=arena,
            timestamp_seconds=ts,
        )

    bull = _make_bull("B-0001", first_s=1.0, last_s=15.0)
    ev = _make_event(
        "EV-0001",
        start_s=2.0,
        end_s=11.0,
        anatomical_region="bull_hump",
    )

    results = evaluate_session_winners(
        session_id="JLK-TEST-WIN",
        bulls=[bull],
        events=[ev],
        trajectory_tracker=tracker,
        arena_analyzer=analyzer,
        anatomy_available=True,
        video_duration_seconds=20.0,
    )

    res = results[0]
    assert res.observed_bull_jump_count >= 3
    assert res.hold_jump_count >= 3
    assert res.predicted_result == "Tamer Likely Won"
    assert "three_bull_jumps" in res.winning_criteria_satisfied


def test_disqualification_rules_override_hump_hold():
    arena = ArenaConfiguration(
        exit_line=LineRegion(
            start=Point2D(x=0.8, y=0.2),
            end=Point2D(x=0.8, y=0.8),
            enabled=True,
        )
    )
    analyzer = ArenaAnalyzer(arena, 1000, 500)
    tracker = BullTrajectoryTracker(1000, 500)

    # T-0001: hump hold 32s, but also holds horns -> disqualified (horn_hold)
    # T-0002: holds tail -> disqualified (tail_hold)
    # T-0003: holds hind legs -> disqualified (leg_hold)
    # T-0004: blocks bull exit line & physical abuse foul detected
    tracker.record_frame(
        bulls=[{"bull_id": "B-0001", "bbox": (760.0, 200.0, 860.0, 300.0)}],
        tamers=[{"tamer_id": "T-0004", "bbox": (785.0, 220.0, 825.0, 320.0)}],
        arena=arena,
        timestamp_seconds=10.0,
    )
    tracker.record_foul_detections(
        foul_boxes=[(775.0, 215.0, 835.0, 285.0)],
        bulls=[{"bull_id": "B-0001", "bbox": (760.0, 200.0, 860.0, 300.0)}],
        tamers=[{"tamer_id": "T-0004", "bbox": (785.0, 220.0, 825.0, 320.0)}],
    )

    bull = _make_bull("B-0001", first_s=1.0, last_s=45.0)
    events = [
        _make_event("EV-1", tamer_id="T-0001", start_s=2.0, end_s=34.0, anatomical_region="bull_hump"),
        _make_event("EV-2", tamer_id="T-0001", start_s=12.0, end_s=13.5, anatomical_region="bull_horn"),
        _make_event("EV-3", tamer_id="T-0002", start_s=15.0, end_s=16.5, anatomical_region="bull_tail"),
        _make_event("EV-4", tamer_id="T-0003", start_s=20.0, end_s=21.2, anatomical_region="bull_hind_legs"),
    ]

    results = evaluate_session_winners(
        session_id="JLK-TEST-WIN",
        bulls=[bull],
        events=events,
        trajectory_tracker=tracker,
        arena_analyzer=analyzer,
        anatomy_available=True,
        video_duration_seconds=50.0,
    )

    res = results[0]
    assert res.predicted_result == "Tamer Disqualified"
    assert set(res.rule_violations) >= {
        "horn_hold",
        "tail_hold",
        "leg_hold",
        "exit_blocking",
        "physical_abuse",
    }


def test_bull_likely_won_when_attempts_fail():
    arena = ArenaConfiguration(
        calibration=CalibrationConfig(
            enabled=True,
            point_a=Point2D(x=0.1, y=0.5),
            point_b=Point2D(x=0.3, y=0.5),
            real_distance_meters=10.0,
        )
    )
    analyzer = ArenaAnalyzer(arena, 1000, 500)
    tracker = BullTrajectoryTracker(1000, 500)

    bull = _make_bull("B-0001", first_s=1.0, last_s=25.0)
    # Brief 1.5s hump hold, <15m, <30s, 0 jumps
    ev = _make_event("EV-1", start_s=5.0, end_s=6.5, anatomical_region="bull_hump")

    results = evaluate_session_winners(
        session_id="JLK-TEST-WIN",
        bulls=[bull],
        events=[ev],
        trajectory_tracker=tracker,
        arena_analyzer=analyzer,
        anatomy_available=True,
        video_duration_seconds=30.0,
    )

    res = results[0]
    assert res.predicted_result == "Bull Likely Won"
    assert res.winning_criteria_satisfied == []
    assert res.uncertain is False


def test_wrist_proximity_alone_never_counts_as_confirmed_hold():
    arena = ArenaConfiguration()
    analyzer = ArenaAnalyzer(arena, 1280, 720)
    tracker = BullTrajectoryTracker(1280, 720)

    bull = _make_bull("B-0001", first_s=1.0, last_s=45.0)
    # 35s of proximity ONLY ("person_near_bull"), no actual hold
    prox_ev = _make_event(
        "EV-PROX",
        start_s=2.0,
        end_s=37.0,
        event_type="person_near_bull",
        anatomical_region="general_body",
        action_label="near_bull",
    )

    results = evaluate_session_winners(
        session_id="JLK-TEST-WIN",
        bulls=[bull],
        events=[prox_ev],
        trajectory_tracker=tracker,
        arena_analyzer=analyzer,
        anatomy_available=True,
        video_duration_seconds=50.0,
    )

    res = results[0]
    assert res.predicted_result == "Bull Likely Won"
    assert res.observed_holding_duration_seconds == 0.0
    assert res.associated_tamer_id is None


def test_uncertain_cases_require_manual_review():
    arena = ArenaConfiguration()
    analyzer = ArenaAnalyzer(arena, 1280, 720)
    tracker = BullTrajectoryTracker(1280, 720)

    # Case 1: anatomy_available=False with sustained general contact
    bull1 = _make_bull("B-0001", first_s=1.0, last_s=25.0)
    ev1 = _make_event(
        "EV-1",
        bull_id="B-0001",
        start_s=3.0,
        end_s=10.0,
        anatomical_region="general_body",
    )

    # Case 2: anatomy_available=True, footage cut off mid-hold at end of clip
    bull2 = _make_bull("B-0002", first_s=10.0, last_s=29.8)
    ev2 = _make_event(
        "EV-2",
        bull_id="B-0002",
        start_s=22.0,
        end_s=29.6,
        anatomical_region="bull_hump",
    )

    results = evaluate_session_winners(
        session_id="JLK-TEST-WIN",
        bulls=[bull1, bull2],
        events=[ev1, ev2],
        trajectory_tracker=tracker,
        arena_analyzer=analyzer,
        anatomy_available=False,
        video_duration_seconds=30.0,
    )
    assert results[0].predicted_result == "Manual Review Required"
    assert results[0].uncertain is True
    assert any("best.pt" in r for r in results[0].uncertainty_reasons)

    res_cutoff = evaluate_session_winners(
        session_id="JLK-TEST-WIN",
        bulls=[bull2],
        events=[ev2],
        trajectory_tracker=tracker,
        arena_analyzer=analyzer,
        anatomy_available=True,
        video_duration_seconds=30.0,
    )[0]
    assert res_cutoff.predicted_result == "Manual Review Required"
    assert res_cutoff.uncertain is True
    assert any("ends while tamer contact" in r for r in res_cutoff.uncertainty_reasons)


def test_winner_api_clips_judge_verification_and_exports(client, isolated_env, video_factory, tmp_path):
    _, repo = isolated_env
    mp4_path = video_factory(tmp_path / "arena_win.mp4", num_frames=48, fps=12.0)

    vid = VideoMetadata(
        video_id="VID-WIN",
        filename="arena_win.mp4",
        original_filename="arena_win.mp4",
        file_path=str(mp4_path),
        file_size_bytes=mp4_path.stat().st_size,
        duration_seconds=4.0,
        width=320,
        height=240,
        fps=12.0,
        total_frames=48,
    )
    repo.save_video(vid)

    sid = "JLK-WIN-API"
    meta = SessionMetadata(
        session_id=sid,
        video_id="VID-WIN",
        video_name="arena_win.mp4",
        status="completed",
        duration_seconds=4.0,
        total_frames=48,
        fps=12.0,
        width=320,
        height=240,
        anatomy_available=True,
    )
    repo.create_session(meta, AnalysisConfiguration())
    repo.save_bulls(sid, [_make_bull("B-0001", first_s=0.2, last_s=3.5)])
    repo.save_tamers(sid, [])
    repo.save_interactions_bulk(
        sid,
        [
            InteractionEvent(
                event_id="EV-0001",
                session_id=sid,
                bull_id="B-0001",
                tamer_id="T-0001",
                event_type="sustained_apparent_contact",
                anatomical_region="bull_hump",
                action_label="bull_holding",
                start_seconds=0.5,
                end_seconds=2.5,
                duration_seconds=2.0,
                confidence=0.88,
            )
        ],
    )

    # Trigger lazy evaluation via GET /winners (no winners.json yet)
    r = client.get(f"/api/sessions/{sid}/winners")
    assert r.status_code == 200
    winners = r.json()
    assert len(winners) == 1
    assert winners[0]["bull_id"] == "B-0001"
    assert winners[0]["provisional"] is True
    assert winners[0]["judge_verified_status"] == "unverified"
    assert winners[0]["evidence_clip_path"] is not None

    # Stream playable evidence clip with Range header
    clip_name = Path(winners[0]["evidence_clip_path"]).name
    clip_resp = client.get(
        f"/api/sessions/{sid}/clips/{clip_name}",
        headers={"Range": "bytes=0-127"},
    )
    assert clip_resp.status_code in (200, 206)
    assert len(clip_resp.content) > 0

    # Authorised judge overrides / approves result
    patch_resp = client.patch(
        f"/api/sessions/{sid}/winners/B-0001/verify",
        json={
            "judge_verified_status": "approved",
            "judge_note": "Confirmed on video replay.",
        },
    )
    assert patch_resp.status_code == 200
    updated = patch_resp.json()
    assert updated["provisional"] is False
    assert updated["judge_verified_status"] == "approved"
    assert updated["judge_note"] == "Confirmed on video replay."

    # Verify persistence across subsequent GET
    r2 = client.get(f"/api/sessions/{sid}/winners")
    assert r2.status_code == 200
    assert r2.json()[0]["provisional"] is False
    assert r2.json()[0]["judge_verified_status"] == "approved"

    # CSV and XLSX exports include Winner Analysis data
    csv_resp = client.get(f"/api/sessions/{sid}/export/csv")
    assert csv_resp.status_code == 200
    assert "PROVISIONAL JALLIKATTU WINNER ANALYSIS" in csv_resp.text

    xlsx_resp = client.get(f"/api/sessions/{sid}/export/xlsx")
    assert xlsx_resp.status_code == 200
    assert len(xlsx_resp.content) > 100


def test_single_frame_passerby_and_bystander_above_bull_never_trigger_holding(tmp_path):
    """Ensure 0.00s passerby grazes and spectators standing behind a bull never promote to bull_holding."""
    import numpy as np
    from app.analytics.interaction_analyzer import InteractionAnalyzer

    arena = ArenaConfiguration()
    aa = ArenaAnalyzer(arena, 1280, 720)
    ia = InteractionAnalyzer(
        session_id="JLK-TEST-FILTER",
        screenshots_dir=tmp_path / "shots",
        arena_analyzer=aa,
        anatomy_available=False,
        min_sustained_frames=2,
        max_gap_frames=4,
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bulls = [{"bull_id": "B-0001", "bbox": [400.0, 300.0, 820.0, 620.0], "conf": 0.85}]

    # T-0001 stands behind fence above bull (y=60..340) with shallow overlap and wrists above bull_y1
    kpts_fence = [{"index": i, "name": f"k{i}", "x": 0.0, "y": 0.0, "conf": 0.0, "visible": False} for i in range(17)]
    kpts_fence[9] = {"index": 9, "name": "left_wrist", "x": 600.0, "y": 240.0, "conf": 0.85, "visible": True}
    kpts_fence[10] = {"index": 10, "name": "right_wrist", "x": 640.0, "y": 245.0, "conf": 0.85, "visible": True}

    # T-0002 walks next to bull with a single-frame shallow rim graze
    kpts_passer = [{"index": i, "name": f"k{i}", "x": 0.0, "y": 0.0, "conf": 0.0, "visible": False} for i in range(17)]
    kpts_passer[9] = {"index": 9, "name": "left_wrist", "x": 405.0, "y": 540.0, "conf": 0.80, "visible": True}

    for fidx in range(4):
        tamers = [
            {"tamer_id": "T-0001", "bbox": [550.0, 60.0, 670.0, 340.0], "conf": 0.80, "keypoints": kpts_fence},
        ]
        if fidx == 1:
            tamers.append(
                {"tamer_id": "T-0002", "bbox": [310.0, 310.0, 420.0, 660.0], "conf": 0.85, "keypoints": kpts_passer}
            )
        ia.step(frame, fidx, fidx * 0.25, bulls, tamers, [])

    events = ia.flush_all()
    assert not any(e.action_label == "bull_holding" for e in events)


def test_events_action_label_filter_and_bull_face_hallucination_guard(client, isolated_env):
    """Verify action_label=bull_holding pagination filter & bull-face hallucination removal."""
    from app.inference.object_detector import ObjectDetection
    from app.inference.pose_detector import Keypoint2D, PoseDetection
    from app.video.frame_processor import _merge_clinging_pose_persons

    bulls = [ObjectDetection("bull", 19, "cow", 0.85, (100.0, 100.0, 600.0, 500.0))]
    # Fake bull-face person box fully inside bull box with only nose/empty upper body -> filtered out
    fake_face = ObjectDetection("person", 0, "person", 0.45, (180.0, 140.0, 320.0, 320.0))
    # Hallucinated pose on horns with only 1 visible point -> not merged
    empty_kpts = [Keypoint2D(i, f"k{i}", 0.0, 0.0, 0.0, False) for i in range(17)]
    empty_kpts[0] = Keypoint2D(0, "nose", 230.0, 180.0, 0.5, True)
    fake_pose = PoseDetection(bbox=(180.0, 140.0, 320.0, 320.0), conf=0.55, keypoints=empty_kpts)

    # Valid hugging pose with visible shoulder + elbow -> preserved/merged
    valid_kpts = [Keypoint2D(i, f"k{i}", 0.0, 0.0, 0.0, False) for i in range(17)]
    valid_kpts[5] = Keypoint2D(5, "left_shoulder", 350.0, 150.0, 0.8, True)
    valid_kpts[7] = Keypoint2D(7, "left_elbow", 370.0, 210.0, 0.75, True)
    real_pose = PoseDetection(bbox=(300.0, 80.0, 440.0, 360.0), conf=0.62, keypoints=valid_kpts)

    merged = _merge_clinging_pose_persons(bulls, [fake_face], [fake_pose, real_pose])
    assert len(merged) == 1
    assert merged[0].bbox == (300.0, 80.0, 440.0, 360.0)

    # Verify action_label=bull_holding filtering endpoint
    _, repo = isolated_env
    sid = "JLK-HOLD-FLT"
    repo.create_session(
        SessionMetadata(session_id=sid, video_id="VID-X", video_name="x.mp4", status="completed"),
        AnalysisConfiguration(),
    )
    repo.save_interactions_bulk(
        sid,
        [
            _make_event("EV-NEAR", event_type="person_near_bull", action_label="near_bull", start_s=1.0, end_s=2.0),
            _make_event("EV-HOLD", event_type="sustained_apparent_contact", action_label="bull_holding", start_s=3.0, end_s=6.0),
        ],
    )
    resp = client.get(f"/api/sessions/{sid}/events", params={"action_label": "bull_holding"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 1
    assert [it["event_id"] for it in data["items"]] == ["EV-HOLD"]


def test_rfdetr_anatomy_good_hump_vs_foul_horn_tail_leg_rules(tmp_path):
    """Verify RF-DETR model loads for anatomy & foul roles and classifies hump=GOOD vs horn/tail/legs=FOUL."""
    import numpy as np
    from app.analytics.interaction_analyzer import InteractionAnalyzer
    from app.inference.anatomy_detector import AnatomyDetector
    from app.inference.model_manager import ModelManager

    mm = ModelManager()
    status = mm.get_status()
    assert status.anatomy_available is True
    assert status.foul_available is True
    assert "bull_hump" in status.anatomy_model.class_names.values()
    assert "bull_horn" in status.anatomy_model.class_names.values()
    assert "bull_tail" in status.anatomy_model.class_names.values()
    assert "bull_hind_legs" in status.anatomy_model.class_names.values()

    anat_det = AnatomyDetector(mm)
    assert anat_det.is_available is True
    assert anat_det.has_foul_classes is True

    # Test GOOD hump hold vs FOUL horn hold via InteractionAnalyzer + evaluate_session_winners
    arena = ArenaConfiguration()
    aa = ArenaAnalyzer(arena, 1280, 720)
    ia = InteractionAnalyzer("JLK-RF-RULE", tmp_path / "shots", aa, anatomy_available=True, min_sustained_frames=2)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bulls = [{"bull_id": "B-0001", "bbox": [300.0, 200.0, 900.0, 620.0], "conf": 0.90}]
    anatomies = [
        {"label": "bull_hump", "raw_class_name": "bull_hump", "conf": 0.91, "bbox": [520.0, 220.0, 660.0, 340.0], "bull_id": "B-0001"},
        {"label": "bull_tail", "raw_class_name": "bull_tail", "conf": 0.88, "bbox": [310.0, 350.0, 370.0, 560.0], "bull_id": "B-0001"},
    ]

    def _kpts(wx, wy):
        ks = [{"index": i, "name": f"k{i}", "x": 0.0, "y": 0.0, "conf": 0.0, "visible": False} for i in range(17)]
        ks[9] = {"index": 9, "name": "left_wrist", "x": wx, "y": wy, "conf": 0.85, "visible": True}
        return ks

    tamers = [
        {"tamer_id": "T-GOOD", "bbox": [500.0, 140.0, 680.0, 440.0], "conf": 0.85, "keypoints": _kpts(580.0, 270.0)},
        {"tamer_id": "T-FOUL", "bbox": [260.0, 260.0, 390.0, 580.0], "conf": 0.85, "keypoints": _kpts(340.0, 430.0)},
    ]
    for fidx in range(3):
        ia.step(frame, fidx, fidx * 0.5, bulls, tamers, anatomies)
    evs = ia.flush_all()

    good_evs = [e for e in evs if e.tamer_id == "T-GOOD"]
    foul_evs = [e for e in evs if e.tamer_id == "T-FOUL"]
    assert good_evs and good_evs[0].anatomical_region == "bull_hump" and good_evs[0].safety_review_flag is False
    assert foul_evs and foul_evs[0].anatomical_region == "bull_tail" and foul_evs[0].safety_review_flag is True
    assert "FOUL FOUND" in (foul_evs[0].safety_reason or "")


def test_foul_only_and_safety_only_event_filtering(client, isolated_env):
    _, repo = isolated_env
    sid = "JLK-FOUL-SEP"
    repo.create_session(
        SessionMetadata(session_id=sid, video_id="VID-F", video_name="f.mp4", status="completed"),
        AnalysisConfiguration(),
    )
    ev_hump = _make_event(
        "EV-HUMP",
        event_type="sustained_apparent_contact",
        anatomical_region="bull_hump",
        action_label="bull_holding",
        start_s=2.0,
        end_s=5.0,
    )
    ev_horn = _make_event(
        "EV-HORN",
        event_type="sustained_apparent_contact",
        anatomical_region="bull_horn",
        action_label="bull_holding",
        start_s=7.0,
        end_s=9.0,
    )
    ev_horn.safety_review_flag = True
    ev_tail = _make_event(
        "EV-TAIL",
        event_type="uncertain_interaction",
        anatomical_region="bull_tail",
        action_label="uncertain_contact",
        start_s=11.0,
        end_s=11.5,
    )
    ev_tail.safety_review_flag = True
    repo.save_interactions_bulk(sid, [ev_hump, ev_horn, ev_tail])

    valid_holds = client.get(
        f"/api/sessions/{sid}/events", params={"action_label": "bull_holding", "foul_only": False}
    )
    assert valid_holds.status_code == 200
    assert [it["event_id"] for it in valid_holds.json()["items"]] == ["EV-HUMP"]

    fouls = client.get(f"/api/sessions/{sid}/events", params={"foul_only": True})
    assert fouls.status_code == 200
    assert [it["event_id"] for it in fouls.json()["items"]] == ["EV-HORN", "EV-TAIL"]


def test_extract_event_evidence_clips_populates_hold_and_foul_paths(tmp_path, monkeypatch):
    from app.analytics import winner_analyzer as wa

    src_vid = tmp_path / "source.mp4"
    src_vid.write_bytes(b"dummy-mp4")
    clips_dir = tmp_path / "clips"

    calls = []

    def _fake_extract(source_video, output_clip, start_seconds, end_seconds, max_duration_seconds=25.0):
        calls.append(output_clip.name)
        output_clip.parent.mkdir(parents=True, exist_ok=True)
        output_clip.write_bytes(b"mp4data")
        return str(output_clip)

    monkeypatch.setattr(wa, "resolve_ffmpeg_executable", lambda: "ffmpeg")
    monkeypatch.setattr(wa, "extract_evidence_clip", _fake_extract)

    ev_l = _make_event("EV-L", anatomical_region="bull_hump", action_label="bull_holding", start_s=4.0, end_s=6.0)
    ev_l.wrist = "left"
    ev_r = _make_event("EV-R", anatomical_region="bull_hump", action_label="bull_holding", start_s=4.0, end_s=6.0)
    ev_r.wrist = "right"
    ev_f = _make_event("EV-F", anatomical_region="bull_horn", action_label="apparent_contact", start_s=8.0, end_s=9.0)
    ev_f.safety_review_flag = True
    ev_n = _make_event(
        "EV-N",
        event_type="person_near_bull",
        anatomical_region="general_body",
        action_label="near_bull",
        start_s=1.0,
        end_s=2.0,
    )

    count = wa.extract_event_evidence_clips([ev_l, ev_r, ev_f, ev_n], src_vid, clips_dir)
    assert count == 2
    assert calls == ["hold_EV-L.mp4", "foul_EV-F.mp4"]
    assert ev_l.evidence_clip_path and ev_l.evidence_clip_path == ev_r.evidence_clip_path
    assert ev_f.evidence_clip_path and "foul_EV-F.mp4" in ev_f.evidence_clip_path
    assert ev_n.evidence_clip_path is None


def test_fast_preset_params_within_five_min_budget():
    from app.video.frame_processor import resolve_preset_params

    cfg = AnalysisConfiguration(preset="fast")
    assert cfg.generate_annotated_video is False
    params = resolve_preset_params(cfg)
    assert params["imgsz"] == 416
    assert params["scout_imgsz"] == 320
    assert params["target_fps"] <= 1.5
    assert params["clash_fps"] >= 2.5


def test_reclassify_near_bull_to_valid_hump_hold_and_tamer_reid(tmp_path):
    import numpy as np
    from app.analytics.interaction_analyzer import InteractionAnalyzer

    aa = ArenaAnalyzer(ArenaConfiguration(), 1280, 720)
    ia = InteractionAnalyzer("JLK-HUMP-PROMO", tmp_path / "shots", aa, anatomy_available=True)
    ev = _make_event(
        "EV-NEAR-HUMP",
        event_type="person_near_bull",
        anatomical_region="general_body",
        action_label="near_bull",
        start_s=4.0,
        end_s=6.0,
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    ok = ia.reclassify_event_from_anatomies(
        ev,
        frame,
        (300.0, 200.0, 900.0, 620.0),
        (510.0, 140.0, 660.0, 420.0),
        (580.0, 250.0),
        [{"label": "bull_hump", "raw_class_name": "bull_hump", "conf": 0.90, "bbox": [520.0, 210.0, 650.0, 320.0], "bull_id": "B-0001"}],
    )
    assert ok is True
    assert ev.anatomical_region == "bull_hump"
    assert ev.action_label == "bull_holding"
    assert ev.safety_review_flag is False


def test_dinov2_breed_classifier_loads_and_predicts_real_crop(client):
    """Verify DINOv2 encoder + LinearSVC breed classifier ONNX package loads via ModelManager and predicts cleanly."""
    import numpy as np
    from PIL import Image
    from app.inference.model_manager import ModelManager

    mm = ModelManager()
    status = mm.get_status()
    assert status.breed_available is True
    assert status.breed_model is not None
    assert status.breed_model.class_names == {
        0: "Other",
        1: "Bargur",
        2: "Kangayam",
        3: "Pulikulam",
        4: "Umblachery",
    }

    clf = mm.load_model("breed")
    assert clf is not None

    # Validate /api/models includes breed_available
    resp = client.get("/api/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["breed_available"] is True
    assert body["breed_model"]["role"] == "breed"

    # Run end-to-end sequential encoder + classifier prediction on a sample image
    img = Image.fromarray(np.full((300, 400, 3), 120, dtype=np.uint8))
    breed_name, conf, probs = clf.predict_pil(img)
    assert breed_name in {"Other", "Bargur", "Kangayam", "Pulikulam", "Umblachery"}
    assert conf is not None and 0.0 <= conf <= 1.0
    assert abs(sum(probs.values()) - 1.0) <= 0.02


def test_false_positive_guards_foreground_single_frame_tail_and_rfdetr_thresholds(tmp_path):
    """Verify foreground spectators, 1-frame 0.00s fouls, outstretched air hands, and class thresholds."""
    import numpy as np
    from app.analytics.arena_analyzer import ArenaAnalyzer
    from app.analytics.interaction_analyzer import InteractionAnalyzer
    from app.inference.anatomy_detector import RFDETR_CLASS_THRESHOLDS
    from app.schemas.models import ArenaConfiguration

    assert RFDETR_CLASS_THRESHOLDS == {
        "bull_hind_legs": 0.40,
        "bull_horn": 0.35,
        "bull_hump": 0.40,
        "bull_tail": 0.35,
    }

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    arena = ArenaAnalyzer(ArenaConfiguration(), 1280, 720)
    ia = InteractionAnalyzer("S-FP-GUARD", tmp_path / "shots", arena, anatomy_available=True, min_sustained_frames=2)

    bulls = [{"bull_id": "B-0001", "bbox": [450.0, 260.0, 780.0, 520.0], "conf": 0.92}]
    anatomies = [
        {"label": "bull_hump", "raw_class_name": "bull_hump", "conf": 0.85, "bbox": [520.0, 265.0, 650.0, 360.0], "bull_id": "B-0001"},
        {"label": "bull_horn", "raw_class_name": "bull_horn", "conf": 0.82, "bbox": [720.0, 270.0, 780.0, 330.0], "bull_id": "B-0001"},
        {"label": "bull_tail", "raw_class_name": "bull_tail", "conf": 0.80, "bbox": [450.0, 340.0, 485.0, 480.0], "bull_id": "B-0001"},
        {"label": "bull_hind_legs", "raw_class_name": "bull_hind_legs", "conf": 0.84, "bbox": [470.0, 420.0, 560.0, 520.0], "bull_id": "B-0001"},
    ]

    fg_spectator = {
        "tamer_id": "T-FG",
        "bbox": [480.0, 310.0, 640.0, 715.0],
        "conf": 0.88,
        "keypoints": [],
    }
    air_kpts = [{"index": i, "name": f"kp{i}", "x": 0.0, "y": 0.0, "conf": 0.0, "visible": False} for i in range(17)]
    air_kpts[9] = {"index": 9, "name": "left_wrist", "x": 432.0, "y": 400.0, "conf": 0.85, "visible": True}
    air_tamer = {
        "tamer_id": "T-AIR",
        "bbox": [350.0, 290.0, 445.0, 520.0],
        "conf": 0.86,
        "keypoints": air_kpts,
    }
    horn_kpts = [{"index": i, "name": f"kp{i}", "x": 0.0, "y": 0.0, "conf": 0.0, "visible": False} for i in range(17)]
    horn_kpts[10] = {"index": 10, "name": "right_wrist", "x": 750.0, "y": 300.0, "conf": 0.88, "visible": True}
    one_frame_tamer = {
        "tamer_id": "T-ONEFRAME",
        "bbox": [740.0, 270.0, 860.0, 515.0],
        "conf": 0.85,
        "keypoints": horn_kpts,
    }

    # Full-body chasing tamer at bottom-right grabbing rear-view bull tail (must NOT be rejected)
    chase_kpts = [{"index": i, "name": f"kp{i}", "x": 0.0, "y": 0.0, "conf": 0.0, "visible": False} for i in range(17)]
    chase_kpts[9] = {"index": 9, "name": "left_wrist", "x": 465.0, "y": 410.0, "conf": 0.85, "visible": True}
    chase_kpts[15] = {"index": 15, "name": "left_ankle", "x": 380.0, "y": 700.0, "conf": 0.80, "visible": True}
    chase_tamer = {
        "tamer_id": "T-CHASE-TAIL",
        "bbox": [310.0, 320.0, 445.0, 712.0],
        "conf": 0.88,
        "keypoints": chase_kpts,
    }

    for i in range(4):
        tamers = [fg_spectator, air_tamer, chase_tamer] + ([one_frame_tamer] if i == 0 else [])
        ia.step(frame, i * 10, i * 0.35, bulls, tamers, anatomies)
    ia.flush_all()

    evs = ia.completed_events
    assert not any(e.tamer_id == "T-FG" for e in evs), "Foreground spectator must be rejected"
    assert not any(e.tamer_id == "T-ONEFRAME" for e in evs), "Single-frame 0.00s horn overlap must not fire foul"
    assert not any(
        e.tamer_id == "T-AIR" and e.anatomical_region == "bull_tail" for e in evs
    ), "Outstretched hand in mid-air behind tail must not fire tail foul"
    assert any(
        e.tamer_id == "T-CHASE-TAIL" and e.anatomical_region == "bull_tail" and e.safety_review_flag
        for e in evs
    ), "Full-body chasing tamer grabbing tail at bottom of frame must be detected as a tail foul"


def test_tail_pull_angle_background_depth_and_motion_lock(tmp_path):
    """Verify background runner near vertical hanging tail & unlocked pass-by are rejected, while pulled motion-locked tail passes."""
    import numpy as np
    from app.analytics.arena_analyzer import ArenaAnalyzer
    from app.analytics.interaction_analyzer import InteractionAnalyzer
    from app.schemas.models import ArenaConfiguration

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    arena = ArenaAnalyzer(ArenaConfiguration(), 1280, 720)
    ia = InteractionAnalyzer("S-TAIL-DEPTH", tmp_path / "shots", arena, anatomy_available=True, min_sustained_frames=2)

    # 1) Background runner (T-BG-17) behind bull with naturally hanging vertical tail (35x130, aspect=0.27 < 0.65)
    for i in range(4):
        bulls = [{"bull_id": "B-0001", "bbox": [480.0 + i * 20, 260.0, 810.0 + i * 20, 540.0], "conf": 0.92}]
        vertical_tail = [
            {"label": "bull_tail", "raw_class_name": "bull_tail", "conf": 0.85, "bbox": [465.0 + i * 20, 330.0, 500.0 + i * 20, 460.0], "bull_id": "B-0001"}
        ]
        bg_kpts = [{"index": k, "name": f"kp{k}", "x": 0.0, "y": 0.0, "conf": 0.0, "visible": False} for k in range(17)]
        bg_kpts[9] = {"index": 9, "name": "left_wrist", "x": 462.0 + i * 20, "y": 390.0, "conf": 0.85, "visible": True}
        # Feet at y2=450, clearly above bull hooves y2=540 (background plane!)
        bg_runner = {"tamer_id": "T-BG-17", "bbox": [370.0 + i * 20, 210.0, 470.0 + i * 20, 450.0], "conf": 0.85, "keypoints": bg_kpts}
        ia.step(frame, i * 8, i * 0.30, bulls, [bg_runner], vertical_tail)
    ia.flush_all()
    assert not any(
        e.tamer_id == "T-BG-17" and e.anatomical_region == "bull_tail" for e in ia.completed_events
    ), "Background runner near naturally hanging vertical tail must NOT fire tail foul"

    # 2) Real stretched/pulled tail (110x70, aspect=1.57 >= 0.65) with motion-locked wrist
    ia2 = InteractionAnalyzer("S-TAIL-REAL", tmp_path / "shots2", arena, anatomy_available=True, min_sustained_frames=2)
    for i in range(4):
        dx = i * 25.0
        bulls = [{"bull_id": "B-0001", "bbox": [480.0 + dx, 260.0, 810.0 + dx, 540.0], "conf": 0.92}]
        stretched_tail = [
            {"label": "bull_tail", "raw_class_name": "bull_tail", "conf": 0.86, "bbox": [380.0 + dx, 350.0, 490.0 + dx, 420.0], "bull_id": "B-0001"}
        ]
        real_kpts = [{"index": k, "name": f"kp{k}", "x": 0.0, "y": 0.0, "conf": 0.0, "visible": False} for k in range(17)]
        real_kpts[7] = {"index": 7, "name": "left_elbow", "x": 340.0 + dx, "y": 385.0, "conf": 0.85, "visible": True}
        real_kpts[9] = {"index": 9, "name": "left_wrist", "x": 385.0 + dx, "y": 385.0, "conf": 0.88, "visible": True}
        real_puller = {"tamer_id": "T-REAL-PULL", "bbox": [270.0 + dx, 290.0, 395.0 + dx, 545.0], "conf": 0.88, "keypoints": real_kpts}
        ia2.step(frame, i * 8, i * 0.30, bulls, [real_puller], stretched_tail)
    ia2.flush_all()
    real_fouls = [e for e in ia2.completed_events if e.tamer_id == "T-REAL-PULL" and e.anatomical_region == "bull_tail"]
    assert real_fouls and real_fouls[0].safety_review_flag is True and real_fouls[0].review_status == "pending"
