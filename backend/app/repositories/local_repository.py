"""Local file-system implementation of BaseRepository using JSON and JSONL."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings
from app.repositories.base_repository import BaseRepository
from app.schemas.models import (
    AnalysisConfiguration,
    BullRecord,
    EventReviewStatus,
    FrameDetectionRecord,
    InteractionEvent,
    ProgressState,
    ReviewEventRecord,
    SessionMetadata,
    SessionSummary,
    TamerRecord,
    VideoMetadata,
    WinnerAnalysisResult,
    WinnerJudgeUpdateRequest,
    utc_now_iso,
)
from app.utils.file_utils import append_jsonl, atomic_write_json, atomic_write_text, ensure_within_directory


class LocalRepository(BaseRepository):
    """Stores videos, sessions, analytics, and JSONL event logs on local disk."""

    def __init__(self, storage_dir: Optional[Path] = None) -> None:
        self.storage_dir = (storage_dir or settings.STORAGE_DIR).resolve()
        self.uploads_dir = self.storage_dir / "uploads"
        self.thumbnails_dir = self.storage_dir / "thumbnails"
        self.sessions_dir = self.storage_dir / "sessions"
        self.processed_dir = self.storage_dir / "processed"
        self.reports_dir = self.storage_dir / "reports"
        for d in (
            self.uploads_dir,
            self.thumbnails_dir,
            self.sessions_dir,
            self.processed_dir,
            self.reports_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        self._global_lock = threading.RLock()
        self._session_locks: Dict[str, threading.RLock] = {}

    def _get_lock(self, key: str) -> threading.RLock:
        with self._global_lock:
            if key not in self._session_locks:
                self._session_locks[key] = threading.RLock()
            return self._session_locks[key]

    def _video_meta_path(self, video_id: str) -> Path:
        return ensure_within_directory(self.uploads_dir, self.uploads_dir / f"{video_id}.meta.json")

    def session_path(self, session_id: str) -> Path:
        return ensure_within_directory(self.sessions_dir, self.sessions_dir / session_id)

    def _read_json(self, path: Path) -> Optional[Any]:
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def _read_jsonl(self, path: Path) -> List[Dict[str, Any]]:
        if not path.exists():
            return []
        items: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    items.append(json.loads(stripped))
        return items

    # --- Videos ---
    def save_video(self, video: VideoMetadata) -> VideoMetadata:
        with self._get_lock(f"video:{video.video_id}"):
            atomic_write_json(self._video_meta_path(video.video_id), video.model_dump())
        return video

    def get_video(self, video_id: str) -> Optional[VideoMetadata]:
        try:
            path = self._video_meta_path(video_id)
        except ValueError:
            return None
        data = self._read_json(path)
        return VideoMetadata(**data) if data else None

    def list_videos(self) -> List[VideoMetadata]:
        videos: List[VideoMetadata] = []
        for meta_file in sorted(self.uploads_dir.glob("*.meta.json"), reverse=True):
            data = self._read_json(meta_file)
            if data:
                videos.append(VideoMetadata(**data))
        videos.sort(key=lambda v: v.uploaded_at, reverse=True)
        return videos

    def delete_video(self, video_id: str) -> bool:
        video = self.get_video(video_id)
        if not video:
            return False
        with self._get_lock(f"video:{video_id}"):
            meta_path = self._video_meta_path(video_id)
            if meta_path.exists():
                meta_path.unlink()
            file_path = Path(video.file_path)
            if file_path.exists():
                try:
                    ensure_within_directory(self.uploads_dir, file_path)
                    file_path.unlink()
                except (ValueError, OSError):
                    pass
            if video.thumbnail_path:
                thumb_path = Path(video.thumbnail_path)
                if thumb_path.exists():
                    try:
                        ensure_within_directory(self.thumbnails_dir, thumb_path)
                        thumb_path.unlink()
                    except (ValueError, OSError):
                        pass
        return True

    # --- Sessions ---
    def create_session(
        self,
        metadata: SessionMetadata,
        configuration: AnalysisConfiguration,
    ) -> SessionMetadata:
        sdir = self.session_path(metadata.session_id)
        with self._get_lock(metadata.session_id):
            sdir.mkdir(parents=True, exist_ok=True)
            (sdir / "reports").mkdir(parents=True, exist_ok=True)
            (sdir / "screenshots").mkdir(parents=True, exist_ok=True)
            (sdir / "clips").mkdir(parents=True, exist_ok=True)
            atomic_write_json(sdir / "metadata.json", metadata.model_dump())
            atomic_write_json(sdir / "configuration.json", configuration.model_dump())
            progress = ProgressState(
                session_id=metadata.session_id,
                status=metadata.status,
                total_frames=metadata.total_frames,
            )
            atomic_write_json(sdir / "progress.json", progress.model_dump())
            atomic_write_json(sdir / "summary.json", metadata.summary.model_dump())
            atomic_write_json(sdir / "bulls.json", [])
            atomic_write_json(sdir / "tamers.json", [])
            atomic_write_json(sdir / "winners.json", [])
            for jsonl_name in ("interactions.jsonl", "frame_detections.jsonl", "review_events.jsonl"):
                p = sdir / jsonl_name
                if not p.exists():
                    p.write_text("", encoding="utf-8")
        return metadata

    def update_session(self, metadata: SessionMetadata) -> SessionMetadata:
        metadata.updated_at = utc_now_iso()
        sdir = self.session_path(metadata.session_id)
        with self._get_lock(metadata.session_id):
            sdir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(sdir / "metadata.json", metadata.model_dump())
        return metadata

    def get_session(self, session_id: str) -> Optional[SessionMetadata]:
        try:
            sdir = self.session_path(session_id)
        except ValueError:
            return None
        data = self._read_json(sdir / "metadata.json")
        return SessionMetadata(**data) if data else None

    def list_sessions(self) -> List[SessionMetadata]:
        sessions: List[SessionMetadata] = []
        if not self.sessions_dir.exists():
            return sessions
        for item in self.sessions_dir.iterdir():
            if item.is_dir():
                data = self._read_json(item / "metadata.json")
                if data:
                    sessions.append(SessionMetadata(**data))
        sessions.sort(key=lambda s: s.created_at, reverse=True)
        return sessions

    def delete_session(self, session_id: str) -> bool:
        try:
            sdir = self.session_path(session_id)
        except ValueError:
            return False
        if not sdir.exists():
            return False
        with self._get_lock(session_id):
            shutil.rmtree(sdir, ignore_errors=True)
        return True

    # --- Configuration, Progress, Summary ---
    def save_configuration(
        self, session_id: str, configuration: AnalysisConfiguration
    ) -> AnalysisConfiguration:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            atomic_write_json(sdir / "configuration.json", configuration.model_dump())
        return configuration

    def get_configuration(self, session_id: str) -> Optional[AnalysisConfiguration]:
        try:
            sdir = self.session_path(session_id)
        except ValueError:
            return None
        data = self._read_json(sdir / "configuration.json")
        return AnalysisConfiguration(**data) if data else None

    def save_progress(self, progress: ProgressState) -> ProgressState:
        progress.updated_at = utc_now_iso()
        sdir = self.session_path(progress.session_id)
        with self._get_lock(progress.session_id):
            atomic_write_json(sdir / "progress.json", progress.model_dump())
        return progress

    def get_progress(self, session_id: str) -> Optional[ProgressState]:
        try:
            sdir = self.session_path(session_id)
        except ValueError:
            return None
        with self._get_lock(session_id):
            data = self._read_json(sdir / "progress.json")
        return ProgressState(**data) if data else None

    def save_summary(self, session_id: str, summary: SessionSummary) -> SessionSummary:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            atomic_write_json(sdir / "summary.json", summary.model_dump())
            meta = self.get_session(session_id)
            if meta:
                meta.summary = summary
                self.update_session(meta)
        return summary

    def get_summary(self, session_id: str) -> Optional[SessionSummary]:
        try:
            sdir = self.session_path(session_id)
        except ValueError:
            return None
        data = self._read_json(sdir / "summary.json")
        return SessionSummary(**data) if data else None

    # --- Bulls & Tamers ---
    def save_bull(self, session_id: str, bull: BullRecord) -> BullRecord:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            bulls = self.get_bulls(session_id)
            by_id = {b.bull_id: b for b in bulls}
            by_id[bull.bull_id] = bull
            ordered = [by_id[k].model_dump() for k in sorted(by_id.keys())]
            atomic_write_json(sdir / "bulls.json", ordered)
        return bull

    def save_bulls(self, session_id: str, bulls: List[BullRecord]) -> None:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            ordered = [b.model_dump() for b in sorted(bulls, key=lambda x: x.bull_id)]
            atomic_write_json(sdir / "bulls.json", ordered)

    def get_bulls(self, session_id: str) -> List[BullRecord]:
        sdir = self.session_path(session_id)
        data = self._read_json(sdir / "bulls.json")
        if not data:
            return []
        return [BullRecord(**item) for item in data]

    def get_bull(self, session_id: str, bull_id: str) -> Optional[BullRecord]:
        for bull in self.get_bulls(session_id):
            if bull.bull_id == bull_id:
                return bull
        return None

    def save_tamer(self, session_id: str, tamer: TamerRecord) -> TamerRecord:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            tamers = self.get_tamers(session_id)
            by_id = {t.tamer_id: t for t in tamers}
            by_id[tamer.tamer_id] = tamer
            ordered = [by_id[k].model_dump() for k in sorted(by_id.keys())]
            atomic_write_json(sdir / "tamers.json", ordered)
        return tamer

    def save_tamers(self, session_id: str, tamers: List[TamerRecord]) -> None:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            ordered = [t.model_dump() for t in sorted(tamers, key=lambda x: x.tamer_id)]
            atomic_write_json(sdir / "tamers.json", ordered)

    def get_tamers(self, session_id: str) -> List[TamerRecord]:
        sdir = self.session_path(session_id)
        data = self._read_json(sdir / "tamers.json")
        if not data:
            return []
        return [TamerRecord(**item) for item in data]

    def get_tamer(self, session_id: str, tamer_id: str) -> Optional[TamerRecord]:
        for tamer in self.get_tamers(session_id):
            if tamer.tamer_id == tamer_id:
                return tamer
        return None

    # --- Interactions & Events ---
    def save_interaction(self, session_id: str, event: InteractionEvent) -> InteractionEvent:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            append_jsonl(sdir / "interactions.jsonl", event.model_dump())
        return event

    def save_interactions_bulk(self, session_id: str, events: List[InteractionEvent]) -> None:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            content = "\n".join(json.dumps(e.model_dump(), default=str) for e in events)
            if content:
                content += "\n"
            atomic_write_text(sdir / "interactions.jsonl", content)

    def get_all_events(self, session_id: str) -> List[InteractionEvent]:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            raw = self._read_jsonl(sdir / "interactions.jsonl")
        return [InteractionEvent(**item) for item in raw]

    def get_events(
        self,
        session_id: str,
        bull_id: Optional[str] = None,
        tamer_id: Optional[str] = None,
        event_type: Optional[str] = None,
        action_label: Optional[str] = None,
        review_status: Optional[str] = None,
        safety_only: Optional[bool] = None,
        foul_only: Optional[bool] = None,
        min_confidence: Optional[float] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        page: int = 1,
        page_size: int = 50,
    ) -> Tuple[List[InteractionEvent], int]:
        events = self.get_all_events(session_id)
        foul_regions = ("bull_horn", "bull_tail", "bull_hind_legs")
        filtered: List[InteractionEvent] = []
        for ev in events:
            if bull_id and ev.bull_id != bull_id:
                continue
            if tamer_id and ev.tamer_id != tamer_id:
                continue
            if event_type and ev.event_type != event_type:
                continue
            if action_label and ev.action_label != action_label:
                continue
            if review_status and ev.review_status != review_status:
                continue
            if safety_only is True and not ev.safety_review_flag:
                continue
            if safety_only is False and ev.safety_review_flag:
                continue
            is_foul_ev = ev.anatomical_region in foul_regions
            if foul_only is True and not is_foul_ev:
                continue
            if foul_only is False and is_foul_ev:
                continue
            if min_confidence is not None and (ev.confidence is None or ev.confidence < min_confidence):
                continue
            if start_time is not None and ev.start_seconds < start_time:
                continue
            if end_time is not None and ev.start_seconds > end_time:
                continue
            filtered.append(ev)

        total = len(filtered)
        start_idx = max(0, (page - 1) * page_size)
        end_idx = start_idx + page_size
        return filtered[start_idx:end_idx], total

    def update_review_status(
        self,
        event_id: str,
        review_status: EventReviewStatus,
        review_note: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Optional[InteractionEvent]:
        candidate_sessions = (
            [self.get_session(session_id)] if session_id else self.list_sessions()
        )
        for sess in candidate_sessions:
            if not sess:
                continue
            sid = sess.session_id
            with self._get_lock(sid):
                events = self.get_all_events(sid)
                updated_ev: Optional[InteractionEvent] = None
                prev_status: EventReviewStatus = "pending"
                for ev in events:
                    if ev.event_id == event_id:
                        prev_status = ev.review_status
                        ev.review_status = review_status
                        if review_note is not None:
                            ev.review_note = review_note
                        updated_ev = ev
                        break
                if updated_ev is not None:
                    self.save_interactions_bulk(sid, events)
                    self.append_review_event(
                        sid,
                        ReviewEventRecord(
                            event_id=event_id,
                            session_id=sid,
                            previous_status=prev_status,
                            new_status=review_status,
                            note=review_note,
                        ),
                    )
                    return updated_ev
        return None

    # --- Frame Detections, Checkpoints & Review Events ---
    def append_frame_detection(self, session_id: str, record: FrameDetectionRecord) -> None:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            append_jsonl(sdir / "frame_detections.jsonl", record.model_dump())

    def get_frame_detections(
        self, session_id: str, limit: int = 500, offset: int = 0
    ) -> List[FrameDetectionRecord]:
        sdir = self.session_path(session_id)
        path = sdir / "frame_detections.jsonl"
        if not path.exists():
            return []
        results: List[FrameDetectionRecord] = []
        with self._get_lock(session_id):
            with open(path, "r", encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    if idx < offset:
                        continue
                    if len(results) >= limit:
                        break
                    stripped = line.strip()
                    if stripped:
                        results.append(FrameDetectionRecord(**json.loads(stripped)))
        return results

    def save_checkpoint(self, session_id: str, checkpoint: Dict[str, Any]) -> None:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            atomic_write_json(sdir / "checkpoint.json", checkpoint)

    def get_checkpoint(self, session_id: str) -> Optional[Dict[str, Any]]:
        sdir = self.session_path(session_id)
        return self._read_json(sdir / "checkpoint.json")

    def append_review_event(self, session_id: str, record: ReviewEventRecord) -> None:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            append_jsonl(sdir / "review_events.jsonl", record.model_dump())

    def save_winners(self, session_id: str, winners: List[WinnerAnalysisResult]) -> None:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            ordered = [w.model_dump() for w in sorted(winners, key=lambda x: x.bull_id)]
            atomic_write_json(sdir / "winners.json", ordered)

    def get_winners(self, session_id: str) -> List[WinnerAnalysisResult]:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            data = self._read_json(sdir / "winners.json")
        if not data:
            return []
        return [WinnerAnalysisResult(**item) for item in data]

    def update_winner_judge_status(
        self, session_id: str, bull_id: str, update: WinnerJudgeUpdateRequest
    ) -> Optional[WinnerAnalysisResult]:
        sdir = self.session_path(session_id)
        with self._get_lock(session_id):
            winners = self.get_winners(session_id)
            target: Optional[WinnerAnalysisResult] = None
            for w in winners:
                if w.bull_id == bull_id:
                    w.judge_verified_status = update.judge_verified_status
                    w.judge_override_result = update.judge_override_result
                    w.provisional = update.judge_verified_status == "unverified"
                    if update.judge_note is not None:
                        w.judge_note = update.judge_note
                    target = w
                    break
            if target is not None:
                self.save_winners(session_id, winners)
            return target

    def recover_interrupted_sessions(self) -> int:
        """On server startup, recover any sessions stuck in running/queued state."""
        recovered = 0
        for meta in self.list_sessions():
            if meta.status in ("running", "queued"):
                meta.status = "paused"
                meta.error_message = "Interrupted by server shutdown; ready to resume or restart."
                self.update_session(meta)
                prog = self.get_progress(meta.session_id)
                if prog:
                    prog.status = "paused"
                    prog.stage = "interrupted_recoverable"
                    prog.error_message = meta.error_message
                    self.save_progress(prog)
                recovered += 1
        return recovered


_repo_instance: Optional[LocalRepository] = None


def get_repository() -> LocalRepository:
    """Singleton accessor for the local repository."""
    global _repo_instance
    if _repo_instance is None:
        _repo_instance = LocalRepository()
    return _repo_instance
