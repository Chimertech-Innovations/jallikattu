"""WebSocket endpoint for real-time analysis progress updates."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.repositories.local_repository import get_repository
from app.services.job_manager import get_job_manager

router = APIRouter(tags=["WebSocket"])


@router.websocket("/ws/sessions/{session_id}/progress")
async def websocket_session_progress(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    jm = get_job_manager()
    repo = get_repository()

    jm.broadcaster.subscribe(session_id, websocket)
    try:
        current = repo.get_progress(session_id)
        if current:
            await websocket.send_json(current.model_dump())
        while True:
            # Keep connection alive; ignore client ping/keepalive text
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        jm.broadcaster.unsubscribe(session_id, websocket)
