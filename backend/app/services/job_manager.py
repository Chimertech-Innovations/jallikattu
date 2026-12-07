"""Single-active-job background worker manager and WebSocket progress broadcaster."""

from __future__ import annotations

import asyncio
import threading
from typing import Dict, Optional, Set

from fastapi import WebSocket

from app.inference.model_manager import ModelManager, get_model_manager
from app.repositories.local_repository import LocalRepository, get_repository
from app.schemas.models import ProgressState
from app.utils.logging_utils import logger
from app.video.frame_processor import FrameProcessor


class ProgressBroadcaster:
    """Thread-safe pub/sub bridging worker thread updates to async WebSocket clients."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: Dict[str, Set[WebSocket]] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self, session_id: str, ws: WebSocket) -> None:
        with self._lock:
            self._subscribers.setdefault(session_id, set()).add(ws)

    def unsubscribe(self, session_id: str, ws: WebSocket) -> None:
        with self._lock:
            conns = self._subscribers.get(session_id)
            if conns and ws in conns:
                conns.remove(ws)
                if not conns:
                    self._subscribers.pop(session_id, None)

    def broadcast_from_thread(self, progress: ProgressState) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        with self._lock:
            targets = list(self._subscribers.get(progress.session_id, set()))
        if not targets:
            return
        payload = progress.model_dump()
        for ws in targets:
            try:
                asyncio.run_coroutine_threadsafe(ws.send_json(payload), self._loop)
            except Exception:
                pass


class JobManager:
    """Ensures at most one active analysis job runs at a time to avoid GPU/RAM contention."""

    def __init__(
        self,
        repo: Optional[LocalRepository] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.repo = repo or get_repository()
        self.model_manager = model_manager or get_model_manager()
        self.broadcaster = ProgressBroadcaster()
        self._lock = threading.RLock()
        self._active_session_id: Optional[str] = None
        self._active_processor: Optional[FrameProcessor] = None
        self._active_thread: Optional[threading.Thread] = None

    @property
    def active_session_id(self) -> Optional[str]:
        with self._lock:
            if self._active_thread and self._active_thread.is_alive():
                return self._active_session_id
            return None

    def start_job(self, session_id: str) -> None:
        with self._lock:
            if self._active_thread and self._active_thread.is_alive():
                raise RuntimeError(
                    f"Another analysis job ({self._active_session_id}) is already running. "
                    "Please wait or cancel it before starting a new session."
                )

            session = self.repo.get_session(session_id)
            if not session:
                raise FileNotFoundError(f"Session not found: {session_id}")
            video = self.repo.get_video(session.video_id)
            if not video:
                raise FileNotFoundError(f"Source video not found for session: {session.video_id}")
            config = self.repo.get_configuration(session_id)
            if not config:
                raise FileNotFoundError(f"Configuration missing for session: {session_id}")

            # Reset previous outputs if re-running a session
            self.repo.save_bulls(session_id, [])
            self.repo.save_tamers(session_id, [])
            self.repo.save_interactions_bulk(session_id, [])
            self.repo.save_winners(session_id, [])

            processor = FrameProcessor(
                session=session,
                video=video,
                config=config,
                repo=self.repo,
                model_manager=self.model_manager,
                progress_callback=self.broadcaster.broadcast_from_thread,
            )

            def _runner() -> None:
                try:
                    processor.run()
                finally:
                    with self._lock:
                        if self._active_session_id == session_id:
                            self._active_session_id = None
                            self._active_processor = None
                            self._active_thread = None

            thread = threading.Thread(
                target=_runner, name=f"jalk-worker-{session_id}", daemon=True
            )
            self._active_session_id = session_id
            self._active_processor = processor
            self._active_thread = thread
            thread.start()
            logger.info("Started background analysis thread for session %s", session_id)

    def pause_job(self, session_id: str) -> bool:
        with self._lock:
            if self._active_session_id == session_id and self._active_processor:
                self._active_processor.request_pause()
                return True
            return False

    def resume_job(self, session_id: str) -> bool:
        with self._lock:
            if self._active_session_id == session_id and self._active_processor:
                self._active_processor.request_resume()
                return True
            return False

    def cancel_job(self, session_id: str) -> bool:
        with self._lock:
            if self._active_session_id == session_id and self._active_processor:
                self._active_processor.request_cancel()
                return True
            return False


_job_manager: Optional[JobManager] = None


def get_job_manager() -> JobManager:
    global _job_manager
    if _job_manager is None:
        _job_manager = JobManager()
    return _job_manager
