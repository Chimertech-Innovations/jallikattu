"""Shared pytest fixtures for Jallikattu AI backend tests."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def make_synthetic_mp4(
    path: Path, num_frames: int = 24, fps: float = 12.0, width: int = 320, height: int = 240
) -> Path:
    """Create a real decodable MP4 clip with moving shapes for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 30, dtype=np.uint8)
            x = int(30 + i * 8) % (width - 60)
            cv2.rectangle(frame, (x, 80), (x + 50, 140), (0, 200, 120), -1)
            cv2.circle(frame, (x + 65, 110), 18, (220, 130, 50), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


@pytest.fixture()
def video_factory():
    return make_synthetic_mp4


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch):
    """Isolate storage directories per test without touching real workspace storage."""
    storage_dir = tmp_path / "storage"
    models_dir = BACKEND_DIR.parent / "models"

    from app import config as cfg_mod
    from app.repositories import local_repository as repo_mod
    from app.services import job_manager as jm_mod

    monkeypatch.setattr(cfg_mod.settings, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(cfg_mod.settings, "MODELS_DIR", models_dir)
    monkeypatch.setattr(cfg_mod.settings, "OBJECT_MODEL_PATH", models_dir / "yolov8n.pt")
    monkeypatch.setattr(cfg_mod.settings, "POSE_MODEL_PATH", models_dir / "yolov8n-pose.pt")
    monkeypatch.setattr(cfg_mod.settings, "ANATOMY_MODEL_PATH", models_dir / "best.pt")
    cfg_mod.settings.ensure_directories()

    fresh_repo = repo_mod.LocalRepository(storage_dir=storage_dir)
    monkeypatch.setattr(repo_mod, "_repo_instance", fresh_repo)
    monkeypatch.setattr(jm_mod, "_job_manager", None)

    return storage_dir, fresh_repo


@pytest.fixture()
def client(isolated_env):
    from app.main import app

    with TestClient(app) as tc:
        yield tc
