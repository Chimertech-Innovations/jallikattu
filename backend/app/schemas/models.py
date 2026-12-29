"""Structured Pydantic v2 data schemas for sessions, detections, tracking, and analytics."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


SessionStatus = Literal[
    "created", "queued", "running", "paused", "completed", "cancelled", "failed"
]
AnalysisPreset = Literal["fast", "balanced", "detailed"]
DeviceType = Literal["auto", "cpu", "cuda"]
TrackerType = Literal["bytetrack", "botsort"]
EventReviewStatus = Literal["pending", "confirmed", "rejected", "uncertain"]


class Point2D(BaseModel):
    """Normalized [0..1] 2D coordinate relative to video frame dimensions."""

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class PolygonRegion(BaseModel):
    id: str = "region-1"
    name: str = "Region"
    enabled: bool = True
    points: List[Point2D] = Field(default_factory=list)


class LineRegion(BaseModel):
    id: str = "line-1"
    name: str = "Line"
    enabled: bool = True
    start: Point2D
    end: Point2D
    direction: Literal["left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top", "any"] = "any"


class CalibrationConfig(BaseModel):
    enabled: bool = False
    point_a: Optional[Point2D] = None
    point_b: Optional[Point2D] = None
    real_distance_meters: Optional[float] = Field(default=None, gt=0.0)


class ArenaConfiguration(BaseModel):
    arena_roi: Optional[PolygonRegion] = None
    entry_line: Optional[LineRegion] = None
    exit_line: Optional[LineRegion] = None
    spectator_exclusions: List[PolygonRegion] = Field(default_factory=list)
    logo_exclusions: List[PolygonRegion] = Field(default_factory=list)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)


class OverlayPreferences(BaseModel):
    mode: Literal["simplified", "detailed"] = "detailed"
    show_bull_boxes: bool = True
    show_tamer_boxes: bool = True
    show_bull_ids: bool = True
    show_tamer_ids: bool = True
    show_skeleton: bool = True
    show_left_wrist: bool = True
    show_right_wrist: bool = True
    show_hump: bool = True
    show_horn: bool = True
    show_tail: bool = True
    show_hind_legs: bool = True
    show_confidence: bool = True
    show_arena_boundaries: bool = True
    show_counting_lines: bool = True
    show_interactions: bool = True


class AnalysisConfiguration(BaseModel):
    preset: AnalysisPreset = "fast"
    device: DeviceType = "auto"
    tracker: TrackerType = "bytetrack"
    object_model_name: str = "yolov8n.pt"
    pose_model_name: str = "yolov8n-pose.pt"
    anatomy_model_name: str = "best.pt"
    foul_model_name: str = "foul_model.pt"
    object_conf: float = Field(default=0.35, ge=0.05, le=0.95)
    pose_conf: float = Field(default=0.35, ge=0.05, le=0.95)
    anatomy_conf: float = Field(default=0.30, ge=0.05, le=0.95)
    foul_conf: float = Field(default=0.35, ge=0.05, le=0.95)
    inference_fps: float = Field(default=2.0, ge=1.0, le=60.0)
    processing_resolution: int = Field(default=416, ge=320, le=1920)
    save_frame_detections: bool = False
    generate_annotated_video: bool = False
    arena: ArenaConfiguration = Field(default_factory=ArenaConfiguration)
    overlays: OverlayPreferences = Field(default_factory=OverlayPreferences)


class VideoMetadata(BaseModel):
    video_id: str
    filename: str
    original_filename: str
    file_path: str
    thumbnail_path: Optional[str] = None
    file_size_bytes: int
    duration_seconds: float
    width: int
    height: int
    fps: float
    total_frames: int
    codec: str = "unknown"
    format_name: str = "unknown"
    uploaded_at: str = Field(default_factory=utc_now_iso)


class ModelInfo(BaseModel):
    role: Literal["object", "pose", "anatomy", "foul", "breed"]
    name: str
    path: str
    available: bool
    loaded: bool = False
    class_names: Dict[int, str] = Field(default_factory=dict)
    description: str = ""
    error: Optional[str] = None


class ModelsStatusResponse(BaseModel):
    object_model: ModelInfo
    pose_model: ModelInfo
    anatomy_model: ModelInfo
    foul_model: Optional[ModelInfo] = None
    breed_model: Optional[ModelInfo] = None
    custom_models: List[str] = Field(default_factory=list)
    anatomy_available: bool = False
    foul_available: bool = False
    breed_available: bool = False


class SystemInfoResponse(BaseModel):
    python_version: str
    platform: str
    cpu_count: int
    cpu_info: str
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    cuda_available: bool
    gpu_name: Optional[str] = None
    gpu_memory_gb: Optional[float] = None
    ffmpeg_available: bool
    ffmpeg_path: Optional[str] = None
    active_job_session_id: Optional[str] = None


class HealthResponse(BaseModel):
    status: str = "ok"
    app_name: str
    timestamp: str = Field(default_factory=utc_now_iso)


class PerformanceReport(BaseModel):
    total_video_duration_seconds: float = 0.0
    total_processing_time_seconds: float = 0.0
    sampled_frames: int = 0
    processing_fps: float = 0.0
    avg_frame_latency_ms: float = 0.0
    rtmdet_avg_ms: float = 0.0
    rtmpose_avg_ms: float = 0.0
    rfdetr_avg_ms: float = 0.0
    object_detector_avg_ms: float = 0.0
    total_pipeline_latency_ms: float = 0.0
    execution_provider: str = "CPUExecutionProvider"
    cpu_utilization_percent: Optional[float] = None
    gpu_utilization_percent: Optional[float] = None
    gpu_memory_mb: Optional[float] = None
    models_active: Dict[str, str] = Field(default_factory=dict)
    detection_quality: Dict[str, Any] = Field(default_factory=dict)
    foul_evaluation: Dict[str, Any] = Field(default_factory=dict)
    model_readiness: Dict[str, Any] = Field(default_factory=dict)


class SessionSummary(BaseModel):
    unique_bulls: int = 0
    unique_tamers: int = 0
    bull_entry_count: int = 0
    bull_exit_count: int = 0
    interaction_events: int = 0
    unique_interaction_pairs: int = 0
    avg_tamers_per_bull: float = 0.0
    max_concurrent_interactions: int = 0
    avg_interaction_duration_seconds: float = 0.0
    total_interaction_duration_seconds: float = 0.0
    uncertain_events: int = 0
    safety_review_flags: int = 0
    hump_contacts: int = 0
    horn_contacts: int = 0
    tail_contacts: int = 0
    hind_leg_contacts: int = 0
    general_contacts: int = 0
    holding_actions: int = 0
    foul_detections: int = 0
    possible_duplicate_bull_ids: List[Dict[str, Any]] = Field(default_factory=list)
    possible_duplicate_tamer_ids: List[Dict[str, Any]] = Field(default_factory=list)
    anatomy_available: bool = False
    foul_available: bool = False
    calibration_enabled: bool = False
    pixels_per_meter: Optional[float] = None
    performance_report: Optional[PerformanceReport] = None


class ProgressState(BaseModel):
    session_id: str
    status: SessionStatus = "created"
    stage: str = "idle"
    total_frames: int = 0
    processed_frames: int = 0
    progress_percent: float = 0.0
    current_video_timestamp: float = 0.0
    processing_fps: float = 0.0
    elapsed_seconds: float = 0.0
    estimated_remaining_seconds: Optional[float] = None
    device_used: str = "cpu"
    active_bulls: List[str] = Field(default_factory=list)
    active_tamers: List[str] = Field(default_factory=list)
    recent_events: List[Dict[str, Any]] = Field(default_factory=list)
    current_frame_stats: Dict[str, Any] = Field(default_factory=dict)
    error_message: Optional[str] = None
    updated_at: str = Field(default_factory=utc_now_iso)


class SessionMetadata(BaseModel):
    session_id: str
    video_id: str
    video_name: str
    status: SessionStatus = "created"
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    completed_at: Optional[str] = None
    duration_seconds: float = 0.0
    total_frames: int = 0
    processed_frames: int = 0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    models_used: List[str] = Field(default_factory=list)
    anatomy_available: bool = False
    annotated_video_path: Optional[str] = None
    error_message: Optional[str] = None
    summary: SessionSummary = Field(default_factory=SessionSummary)


class BullRecord(BaseModel):
    bull_id: str
    session_id: str
    first_seen_seconds: float
    last_seen_seconds: float
    entry_timestamp: Optional[float] = None
    exit_timestamp: Optional[float] = None
    unique_tamers: List[str] = Field(default_factory=list)
    unique_tamer_count: int = 0
    interaction_count: int = 0
    hump_contacts: int = 0
    horn_contacts: int = 0
    tail_contacts: int = 0
    hind_leg_contacts: int = 0
    general_contacts: int = 0
    max_simultaneous_interactions: int = 0
    total_interaction_duration_seconds: float = 0.0
    avg_confidence: float = 0.0
    thumbnail_path: Optional[str] = None
    breed: Optional[str] = None
    breed_confidence: Optional[float] = None
    breed_probabilities: Optional[Dict[str, float]] = None
    review_flags: int = 0
    review_status: EventReviewStatus = "pending"
    possible_duplicate_of: Optional[str] = None


class TamerRecord(BaseModel):
    tamer_id: str
    session_id: str
    first_seen_seconds: float
    last_seen_seconds: float
    associated_bull_ids: List[str] = Field(default_factory=list)
    interaction_count: int = 0
    left_wrist_observations: int = 0
    right_wrist_observations: int = 0
    total_contact_duration_seconds: float = 0.0
    uncertain_events: int = 0
    safety_review_observations: int = 0
    review_status: EventReviewStatus = "pending"


class InteractionEvent(BaseModel):
    event_id: str
    session_id: str
    bull_id: str
    tamer_id: str
    event_type: Literal[
        "person_near_bull",
        "possible_anatomical_contact",
        "sustained_apparent_contact",
        "general_bull_contact",
        "uncertain_interaction",
    ]
    anatomical_region: Optional[
        Literal["bull_hump", "bull_horn", "bull_tail", "bull_hind_legs", "general_body"]
    ] = None
    action_label: Optional[str] = None
    wrist: Literal["left", "right", "unknown"] = "unknown"
    start_seconds: float
    end_seconds: Optional[float] = None
    duration_seconds: Optional[float] = None
    confidence: Optional[float] = None
    frame_confidences: List[float] = Field(default_factory=list)
    frame_index: int = 0
    end_frame_index: Optional[int] = None
    safety_review_flag: bool = False
    safety_reason: Optional[str] = None
    review_status: EventReviewStatus = "pending"
    review_note: Optional[str] = None
    screenshot_path: Optional[str] = None
    evidence_clip_path: Optional[str] = None
    concurrent_count: int = 1
    distance_pixels: Optional[float] = None
    distance_meters: Optional[float] = None


class ReviewEventRecord(BaseModel):
    event_id: str
    session_id: str
    previous_status: EventReviewStatus
    new_status: EventReviewStatus
    note: Optional[str] = None
    reviewed_at: str = Field(default_factory=utc_now_iso)


class FrameDetectionRecord(BaseModel):
    frame_index: int
    timestamp_seconds: float
    bulls: List[Dict[str, Any]] = Field(default_factory=list)
    tamers: List[Dict[str, Any]] = Field(default_factory=list)
    anatomies: List[Dict[str, Any]] = Field(default_factory=list)
    active_interactions: List[Dict[str, Any]] = Field(default_factory=list)


class SessionCreateRequest(BaseModel):
    video_id: str
    configuration: AnalysisConfiguration = Field(default_factory=AnalysisConfiguration)


class ReviewUpdateRequest(BaseModel):
    review_status: EventReviewStatus
    review_note: Optional[str] = None


class PaginatedEventsResponse(BaseModel):
    items: List[InteractionEvent]
    total: int
    page: int
    page_size: int
    total_pages: int


class SessionDetailResponse(BaseModel):
    metadata: SessionMetadata
    configuration: AnalysisConfiguration
    progress: ProgressState
    video: Optional[VideoMetadata] = None


PredictedWinnerResult = Literal[
    "Tamer Likely Won",
    "Bull Likely Won",
    "Tamer Disqualified",
    "Manual Review Required",
]

JudgeVerifiedStatus = Literal["unverified", "approved", "overridden"]


class TamerAttemptEvaluation(BaseModel):
    tamer_id: str
    hold_start_seconds: float
    hold_end_seconds: float
    holding_duration_seconds: float
    hump_hold_verified: bool = False
    distance_travelled_pixels: float = 0.0
    distance_travelled_meters: Optional[float] = None
    jumps_during_hold: int = 0
    winning_criteria_satisfied: List[str] = Field(default_factory=list)
    rule_violations: List[str] = Field(default_factory=list)
    attempt_status: Literal["winning_candidate", "unsuccessful", "disqualified", "uncertain"] = "uncertain"
    confidence: float = 0.0
    event_ids: List[str] = Field(default_factory=list)
    screenshots: List[str] = Field(default_factory=list)


class WinnerAnalysisResult(BaseModel):
    bull_id: str
    session_id: str
    bull_breed: Optional[str] = None
    bull_breed_confidence: Optional[float] = None
    associated_tamer_id: Optional[str] = None
    observed_holding_duration_seconds: float = 0.0
    distance_travelled_meters: Optional[float] = None
    distance_travelled_pixels: float = 0.0
    calibration_available: bool = False
    observed_bull_jump_count: int = 0
    hold_jump_count: int = 0
    jump_timestamps: List[float] = Field(default_factory=list)
    winning_criteria_satisfied: List[str] = Field(default_factory=list)
    rule_violations: List[str] = Field(default_factory=list)
    predicted_result: PredictedWinnerResult = "Manual Review Required"
    uncertain: bool = True
    uncertainty_reasons: List[str] = Field(default_factory=list)
    ai_confidence: float = 0.0
    provisional: bool = True
    judge_verified_status: JudgeVerifiedStatus = "unverified"
    judge_override_result: Optional[PredictedWinnerResult] = None
    judge_note: Optional[str] = None
    evidence_start_seconds: float = 0.0
    evidence_end_seconds: float = 0.0
    evidence_screenshots: List[str] = Field(default_factory=list)
    evidence_clip_path: Optional[str] = None
    attempt_evaluations: List[TamerAttemptEvaluation] = Field(default_factory=list)


class WinnerJudgeUpdateRequest(BaseModel):
    judge_verified_status: JudgeVerifiedStatus
    judge_override_result: Optional[PredictedWinnerResult] = None
    judge_note: Optional[str] = None
