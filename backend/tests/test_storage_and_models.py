"""Unit tests for local repository persistence, sanitization, and model management."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.inference.anatomy_detector import AnatomyDetector
from app.inference.model_manager import ModelManager
from app.repositories.local_repository import LocalRepository
from app.schemas.models import (
    AnalysisConfiguration,
    InteractionEvent,
    SessionMetadata,
    VideoMetadata,
)
from app.utils.file_utils import ensure_within_directory, sanitize_filename
from app.video.video_reader import validate_and_extract_metadata


def test_filename_sanitization_and_path_traversal(tmp_path: Path):
    cleaned = sanitize_filename("../../etc/passwd;rm -rf.mp4")
    assert "/" not in cleaned
    assert "\\" not in cleaned
    assert ".." not in cleaned
    assert cleaned.endswith(".mp4")

    base = tmp_path / "uploads"
    base.mkdir()
    with pytest.raises(ValueError):
        ensure_within_directory(base, base / ".." / "secret.txt")


def test_video_metadata_extraction(tmp_path: Path, video_factory):
    vid = video_factory(tmp_path / "sample.mp4", num_frames=30, fps=15.0, width=320, height=240)
    info = validate_and_extract_metadata(vid)
    assert info.width == 320
    assert info.height == 240
    assert info.fps == pytest.approx(15.0, abs=0.5)
    assert info.total_frames == 30
    assert info.duration_seconds == pytest.approx(2.0, abs=0.2)


def test_model_loading_and_missing_anatomy_fallback(isolated_env):
    mm = ModelManager()
    status = mm.get_status()
    assert status.object_model.available is True
    assert status.object_model.loaded is True
    assert status.pose_model.available is True
    assert status.pose_model.loaded is True
    anat = AnatomyDetector(mm)
    if not status.anatomy_model.available:
        assert anat.is_available is False
        dets, _ = anat.detect(
            np.zeros((240, 320, 3), dtype=np.uint8),
            conf=0.3,
            imgsz=320,
            device="cpu",
        )
        assert dets == []


def test_local_repository_reload_and_review_persistence(isolated_env):
    storage_dir, repo = isolated_env
    vid = VideoMetadata(
        video_id="VID-TEST01",
        filename="VID-TEST01_test.mp4",
        original_filename="test.mp4",
        file_path=str(storage_dir / "uploads" / "VID-TEST01_test.mp4"),
        file_size_bytes=1024,
        duration_seconds=2.0,
        width=320,
        height=240,
        fps=15.0,
        total_frames=30,
    )
    repo.save_video(vid)

    meta = SessionMetadata(
        session_id="JLK-20261205-0001",
        video_id="VID-TEST01",
        video_name="test.mp4",
        duration_seconds=2.0,
        total_frames=30,
        fps=15.0,
        width=320,
        height=240,
    )
    cfg = AnalysisConfiguration()
    repo.create_session(meta, cfg)

    ev = InteractionEvent(
        event_id="EV-000001",
        session_id="JLK-20261205-0001",
        bull_id="B-0001",
        tamer_id="T-0001",
        event_type="uncertain_interaction",
        anatomical_region="general_body",
        wrist="left",
        start_seconds=1.0,
        end_seconds=1.5,
        duration_seconds=0.5,
        confidence=0.45,
        review_status="uncertain",
    )
    repo.save_interaction("JLK-20261205-0001", ev)
    updated = repo.update_review_status("EV-000001", "confirmed", "Verified manually")
    assert updated is not None
    assert updated.review_status == "confirmed"

    # Simulate application restart with a new LocalRepository instance
    reloaded = LocalRepository(storage_dir=storage_dir)
    loaded_session = reloaded.get_session("JLK-20261205-0001")
    assert loaded_session is not None
    assert loaded_session.video_name == "test.mp4"
    assert reloaded.get_configuration("JLK-20261205-0001") is not None
    items, total = reloaded.get_events("JLK-20261205-0001")
    assert total == 1
    assert items[0].review_status == "confirmed"
