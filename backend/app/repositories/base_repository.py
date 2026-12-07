"""Abstract repository interface for database-agnostic persistence."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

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
)


class BaseRepository(ABC):
    """Repository contract separating persistence from inference and analytics logic."""

    # --- Videos ---
    @abstractmethod
    def save_video(self, video: VideoMetadata) -> VideoMetadata:
        ...

    @abstractmethod
    def get_video(self, video_id: str) -> Optional[VideoMetadata]:
        ...

    @abstractmethod
    def list_videos(self) -> List[VideoMetadata]:
        ...

    @abstractmethod
    def delete_video(self, video_id: str) -> bool:
        ...

    # --- Sessions ---
    @abstractmethod
    def create_session(
        self,
        metadata: SessionMetadata,
        configuration: AnalysisConfiguration,
    ) -> SessionMetadata:
        ...

    @abstractmethod
    def update_session(self, metadata: SessionMetadata) -> SessionMetadata:
        ...

    @abstractmethod
    def get_session(self, session_id: str) -> Optional[SessionMetadata]:
        ...

    @abstractmethod
    def list_sessions(self) -> List[SessionMetadata]:
        ...

    @abstractmethod
    def delete_session(self, session_id: str) -> bool:
        ...

    # --- Configuration, Progress, Summary ---
    @abstractmethod
    def save_configuration(
        self, session_id: str, configuration: AnalysisConfiguration
    ) -> AnalysisConfiguration:
        ...

    @abstractmethod
    def get_configuration(self, session_id: str) -> Optional[AnalysisConfiguration]:
        ...

    @abstractmethod
    def save_progress(self, progress: ProgressState) -> ProgressState:
        ...

    @abstractmethod
    def get_progress(self, session_id: str) -> Optional[ProgressState]:
        ...

    @abstractmethod
    def save_summary(self, session_id: str, summary: SessionSummary) -> SessionSummary:
        ...

    @abstractmethod
    def get_summary(self, session_id: str) -> Optional[SessionSummary]:
        ...

    # --- Bulls & Tamers ---
    @abstractmethod
    def save_bull(self, session_id: str, bull: BullRecord) -> BullRecord:
        ...

    @abstractmethod
    def save_bulls(self, session_id: str, bulls: List[BullRecord]) -> None:
        ...

    @abstractmethod
    def get_bulls(self, session_id: str) -> List[BullRecord]:
        ...

    @abstractmethod
    def get_bull(self, session_id: str, bull_id: str) -> Optional[BullRecord]:
        ...

    @abstractmethod
    def save_tamer(self, session_id: str, tamer: TamerRecord) -> TamerRecord:
        ...

    @abstractmethod
    def save_tamers(self, session_id: str, tamers: List[TamerRecord]) -> None:
        ...

    @abstractmethod
    def get_tamers(self, session_id: str) -> List[TamerRecord]:
        ...

    @abstractmethod
    def get_tamer(self, session_id: str, tamer_id: str) -> Optional[TamerRecord]:
        ...

    # --- Interactions & Events ---
    @abstractmethod
    def save_interaction(self, session_id: str, event: InteractionEvent) -> InteractionEvent:
        ...

    @abstractmethod
    def save_interactions_bulk(self, session_id: str, events: List[InteractionEvent]) -> None:
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    def update_review_status(
        self,
        event_id: str,
        review_status: EventReviewStatus,
        review_note: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Optional[InteractionEvent]:
        ...

    # --- Optional Frame Detections & Checkpoints ---
    @abstractmethod
    def append_frame_detection(self, session_id: str, record: FrameDetectionRecord) -> None:
        ...

    @abstractmethod
    def get_frame_detections(
        self, session_id: str, limit: int = 500, offset: int = 0
    ) -> List[FrameDetectionRecord]:
        ...

    @abstractmethod
    def save_checkpoint(self, session_id: str, checkpoint: Dict[str, Any]) -> None:
        ...

    @abstractmethod
    def get_checkpoint(self, session_id: str) -> Optional[Dict[str, Any]]:
        ...

    @abstractmethod
    def append_review_event(self, session_id: str, record: ReviewEventRecord) -> None:
        ...

    # --- Winner Analysis ---
    @abstractmethod
    def save_winners(self, session_id: str, winners: List[WinnerAnalysisResult]) -> None:
        ...

    @abstractmethod
    def get_winners(self, session_id: str) -> List[WinnerAnalysisResult]:
        ...

    @abstractmethod
    def update_winner_judge_status(
        self, session_id: str, bull_id: str, update: WinnerJudgeUpdateRequest
    ) -> Optional[WinnerAnalysisResult]:
        ...
