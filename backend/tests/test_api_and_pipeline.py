"""Integration tests for FastAPI routes, video upload, analysis execution, Range streaming, cancel, and WS."""

from __future__ import annotations

import time
from pathlib import Path

from app.repositories.local_repository import get_repository
from app.schemas.models import InteractionEvent


def test_health_models_and_system_info(client):
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    assert r_models.json()["object_model"]["available"] is True

    r_sys = client.get("/api/system/info")
    assert r_sys.status_code == 200
    assert "cpu_count" in r_sys.json()


def test_upload_error_handling_and_end_to_end_session(client, tmp_path: Path, video_factory):
    # 1. Reject unsupported file extension
    bad_ext = client.post(
        "/api/videos/upload",
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    assert bad_ext.status_code == 400

    # 2. Reject corrupted video
    corrupt = client.post(
        "/api/videos/upload",
        files={"file": ("corrupt.mp4", b"corrupted bytes here", "video/mp4")},
    )
    assert corrupt.status_code == 422

    # 3. Upload valid MP4
    mp4_path = video_factory(tmp_path / "clip.mp4", num_frames=16, fps=8.0)
    with open(mp4_path, "rb") as fh:
        up = client.post("/api/videos/upload", files={"file": ("clip.mp4", fh, "video/mp4")})
    assert up.status_code == 200
    video_meta = up.json()
    vid = video_meta["video_id"]
    assert video_meta["total_frames"] == 16

    # Thumbnail & Range streaming check
    thumb = client.get(f"/api/videos/{vid}/thumbnail")
    assert thumb.status_code == 200
    stream_range = client.get(f"/api/videos/{vid}/stream", headers={"Range": "bytes=0-127"})
    assert stream_range.status_code == 206
    assert stream_range.headers["content-range"].startswith("bytes 0-127/")

    # 4. Create session
    sess_resp = client.post(
        "/api/sessions",
        json={
            "video_id": vid,
            "configuration": {
                "preset": "fast",
                "device": "cpu",
                "tracker": "bytetrack",
                "inference_fps": 4,
                "processing_resolution": 320,
                "generate_annotated_video": True,
            },
        },
    )
    assert sess_resp.status_code == 200
    sid = sess_resp.json()["metadata"]["session_id"]

    # 5. Start analysis & connect WebSocket
    start_resp = client.post(f"/api/sessions/{sid}/start")
    assert start_resp.status_code == 200

    with client.websocket_connect(f"/ws/sessions/{sid}/progress") as ws:
        msg = ws.receive_json()
        assert msg["session_id"] == sid

    # Wait for background thread completion (up to 60s on CPU)
    final_status = None
    for _ in range(120):
        prog = client.get(f"/api/sessions/{sid}/progress").json()
        final_status = prog["status"]
        if final_status in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.5)

    assert final_status == "completed"

    # Verify annotated video Range playback & exports
    ann = client.get(f"/api/sessions/{sid}/annotated-video", headers={"Range": "bytes=0-255"})
    assert ann.status_code == 206

    assert client.get(f"/api/sessions/{sid}/export/csv").status_code == 200
    assert client.get(f"/api/sessions/{sid}/export/xlsx").status_code == 200
    assert client.get(f"/api/sessions/{sid}/export/json").status_code == 200
    assert client.get(f"/api/sessions/{sid}/charts").status_code == 200
    assert client.get(f"/api/sessions/{sid}/bulls").status_code == 200
    assert client.get(f"/api/sessions/{sid}/tamers").status_code == 200
    assert client.get(f"/api/sessions/{sid}/events").status_code == 200

    # Test PATCH /api/events/{event_id}/review endpoint
    repo = get_repository()
    repo.save_interaction(
        sid,
        InteractionEvent(
            event_id="EV-999999",
            session_id=sid,
            bull_id="B-0001",
            tamer_id="T-0001",
            event_type="uncertain_interaction",
            wrist="right",
            start_seconds=0.5,
            end_seconds=1.0,
            duration_seconds=0.5,
            confidence=0.42,
            review_status="uncertain",
        ),
    )
    rev = client.patch(
        "/api/events/EV-999999/review",
        json={"review_status": "confirmed", "review_note": "Looks valid"},
    )
    assert rev.status_code == 200
    assert rev.json()["review_status"] == "confirmed"

    # Delete session & video cleanup
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert client.delete(f"/api/videos/{vid}").status_code == 200
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_cancellation_and_duplicate_job_conflict(client, tmp_path: Path, video_factory):
    mp4_path = video_factory(tmp_path / "long_clip.mp4", num_frames=120, fps=10.0)
    with open(mp4_path, "rb") as fh:
        vid = client.post("/api/videos/upload", files={"file": ("long_clip.mp4", fh, "video/mp4")}).json()["video_id"]

    s1 = client.post(
        "/api/sessions",
        json={
            "video_id": vid,
            "configuration": {"preset": "detailed", "device": "cpu", "inference_fps": 10, "processing_resolution": 640},
        },
    ).json()["metadata"]["session_id"]

    s2 = client.post(
        "/api/sessions",
        json={"video_id": vid, "configuration": {"preset": "fast", "device": "cpu"}},
    ).json()["metadata"]["session_id"]

    assert client.post(f"/api/sessions/{s1}/start").status_code == 200

    # Starting a second concurrent job must return 409 Conflict
    conflict = client.post(f"/api/sessions/{s2}/start")
    assert conflict.status_code == 409

    # Cancel s1
    cancel_resp = client.post(f"/api/sessions/{s1}/cancel")
    assert cancel_resp.status_code == 200

    final_status = None
    for _ in range(120):
        st = client.get(f"/api/sessions/{s1}/progress").json()["status"]
        if st in ("cancelled", "completed", "failed"):
            final_status = st
            break
        time.sleep(0.25)

    assert final_status in ("cancelled", "completed")
