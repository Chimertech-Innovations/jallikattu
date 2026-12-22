export type SessionStatus =
  | "created"
  | "queued"
  | "running"
  | "paused"
  | "completed"
  | "cancelled"
  | "failed";

export type AnalysisPreset = "fast" | "balanced" | "detailed";
export type DeviceType = "auto" | "cpu" | "cuda";
export type TrackerType = "bytetrack" | "botsort";
export type EventReviewStatus = "pending" | "confirmed" | "rejected" | "uncertain";

export interface Point2D {
  x: number;
  y: number;
}

export interface PolygonRegion {
  id: string;
  name: string;
  enabled: boolean;
  points: Point2D[];
}

export interface LineRegion {
  id: string;
  name: string;
  enabled: boolean;
  start: Point2D;
  end: Point2D;
  direction: "left_to_right" | "right_to_left" | "top_to_bottom" | "bottom_to_top" | "any";
}

export interface CalibrationConfig {
  enabled: boolean;
  point_a: Point2D | null;
  point_b: Point2D | null;
  real_distance_meters: number | null;
}

export interface ArenaConfiguration {
  arena_roi: PolygonRegion | null;
  entry_line: LineRegion | null;
  exit_line: LineRegion | null;
  spectator_exclusions: PolygonRegion[];
  logo_exclusions: PolygonRegion[];
  calibration: CalibrationConfig;
}

export interface OverlayPreferences {
  mode: "simplified" | "detailed";
  show_bull_boxes: boolean;
  show_tamer_boxes: boolean;
  show_bull_ids: boolean;
  show_tamer_ids: boolean;
  show_skeleton: boolean;
  show_left_wrist: boolean;
  show_right_wrist: boolean;
  show_hump: boolean;
  show_horn: boolean;
  show_tail: boolean;
  show_hind_legs: boolean;
  show_confidence: boolean;
  show_arena_boundaries: boolean;
  show_counting_lines: boolean;
  show_interactions: boolean;
}

export interface AnalysisConfiguration {
  preset: AnalysisPreset;
  device: DeviceType;
  tracker: TrackerType;
  object_model_name: string;
  pose_model_name: string;
  anatomy_model_name: string;
  foul_model_name?: string;
  object_conf: number;
  pose_conf: number;
  anatomy_conf: number;
  foul_conf?: number;
  inference_fps: number;
  processing_resolution: number;
  save_frame_detections: boolean;
  generate_annotated_video: boolean;
  arena: ArenaConfiguration;
  overlays: OverlayPreferences;
}

export interface VideoMetadata {
  video_id: string;
  filename: string;
  original_filename: string;
  file_path: string;
  thumbnail_path: string | null;
  file_size_bytes: number;
  duration_seconds: number;
  width: number;
  height: number;
  fps: number;
  total_frames: number;
  codec: string;
  format_name: string;
  uploaded_at: string;
}

export interface ModelInfo {
  role: "object" | "pose" | "anatomy" | "foul" | "breed";
  name: string;
  path: string;
  available: boolean;
  loaded: boolean;
  class_names: Record<number, string>;
  description: string;
  error: string | null;
}

export interface ModelsStatusResponse {
  object_model: ModelInfo;
  pose_model: ModelInfo;
  anatomy_model: ModelInfo;
  foul_model?: ModelInfo | null;
  breed_model?: ModelInfo | null;
  custom_models: string[];
  anatomy_available: boolean;
  foul_available?: boolean;
  breed_available?: boolean;
}

export interface SystemInfoResponse {
  python_version: string;
  platform: string;
  cpu_count: number;
  cpu_info: string;
  ram_total_gb: number;
  ram_available_gb: number;
  disk_free_gb: number;
  cuda_available: boolean;
  gpu_name: string | null;
  gpu_memory_gb: number | null;
  ffmpeg_available: boolean;
  ffmpeg_path: string | null;
  active_job_session_id: string | null;
}

export interface PerformanceReport {
  total_video_duration_seconds: number;
  total_processing_time_seconds: number;
  sampled_frames: number;
  processing_fps: number;
  avg_frame_latency_ms: number;
  rtmdet_avg_ms: number;
  rtmpose_avg_ms: number;
  rfdetr_avg_ms: number;
  object_detector_avg_ms: number;
  total_pipeline_latency_ms: number;
  execution_provider: string;
  cpu_utilization_percent: number | null;
  gpu_utilization_percent: number | null;
  gpu_memory_mb: number | null;
  models_active: Record<string, string>;
  detection_quality: Record<string, unknown>;
  foul_evaluation: Record<string, unknown>;
  model_readiness: Record<string, unknown>;
}

export interface SessionSummary {
  unique_bulls: number;
  unique_tamers: number;
  bull_entry_count: number;
  bull_exit_count: number;
  interaction_events: number;
  unique_interaction_pairs: number;
  avg_tamers_per_bull: number;
  max_concurrent_interactions: number;
  avg_interaction_duration_seconds: number;
  total_interaction_duration_seconds: number;
  uncertain_events: number;
  safety_review_flags: number;
  hump_contacts: number;
  horn_contacts: number;
  tail_contacts: number;
  hind_leg_contacts: number;
  general_contacts: number;
  holding_actions?: number;
  performance_report?: PerformanceReport | null;
  foul_detections?: number;
  possible_duplicate_bull_ids: Array<Record<string, unknown>>;
  possible_duplicate_tamer_ids: Array<Record<string, unknown>>;
  anatomy_available: boolean;
  foul_available?: boolean;
  calibration_enabled: boolean;
  pixels_per_meter: number | null;
}

export interface ProgressState {
  session_id: string;
  status: SessionStatus;
  stage: string;
  total_frames: number;
  processed_frames: number;
  progress_percent: number;
  current_video_timestamp: number;
  processing_fps: number;
  elapsed_seconds: number;
  estimated_remaining_seconds: number | null;
  device_used: string;
  active_bulls: string[];
  active_tamers: string[];
  recent_events: Array<Record<string, unknown>>;
  current_frame_stats: Record<string, number>;
  error_message: string | null;
  updated_at: string;
}

export interface SessionMetadata {
  session_id: string;
  video_id: string;
  video_name: string;
  status: SessionStatus;
  created_at: string;
  updated_at: string;
  completed_at: string | null;
  duration_seconds: number;
  total_frames: number;
  processed_frames: number;
  fps: number;
  width: number;
  height: number;
  models_used: string[];
  anatomy_available: boolean;
  annotated_video_path: string | null;
  error_message: string | null;
  summary: SessionSummary;
}

export interface SessionDetailResponse {
  metadata: SessionMetadata;
  configuration: AnalysisConfiguration;
  progress: ProgressState;
  video: VideoMetadata | null;
}

export interface BullRecord {
  bull_id: string;
  session_id: string;
  first_seen_seconds: number;
  last_seen_seconds: number;
  entry_timestamp: number | null;
  exit_timestamp: number | null;
  unique_tamers: string[];
  unique_tamer_count: number;
  interaction_count: number;
  hump_contacts: number;
  horn_contacts: number;
  tail_contacts: number;
  hind_leg_contacts: number;
  general_contacts: number;
  max_simultaneous_interactions: number;
  total_interaction_duration_seconds: number;
  avg_confidence: number;
  thumbnail_path: string | null;
  breed?: string | null;
  breed_confidence?: number | null;
  breed_probabilities?: Record<string, number> | null;
  review_flags: number;
  review_status: EventReviewStatus;
  possible_duplicate_of: string | null;
}

export interface TamerRecord {
  tamer_id: string;
  session_id: string;
  first_seen_seconds: number;
  last_seen_seconds: number;
  associated_bull_ids: string[];
  interaction_count: number;
  left_wrist_observations: number;
  right_wrist_observations: number;
  total_contact_duration_seconds: number;
  uncertain_events: number;
  safety_review_observations: number;
  review_status: EventReviewStatus;
}

export interface InteractionEvent {
  event_id: string;
  session_id: string;
  bull_id: string;
  tamer_id: string;
  event_type:
    | "person_near_bull"
    | "possible_anatomical_contact"
    | "sustained_apparent_contact"
    | "general_bull_contact"
    | "uncertain_interaction";
  anatomical_region:
    | "bull_hump"
    | "bull_horn"
    | "bull_tail"
    | "bull_hind_legs"
    | "general_body"
    | null;
  action_label?: string | null;
  wrist: "left" | "right" | "unknown";
  start_seconds: number;
  end_seconds: number | null;
  duration_seconds: number | null;
  confidence: number | null;
  frame_index: number;
  end_frame_index: number | null;
  safety_review_flag: boolean;
  safety_reason: string | null;
  review_status: EventReviewStatus;
  review_note: string | null;
  screenshot_path: string | null;
  evidence_clip_path?: string | null;
  concurrent_count: number;
  distance_pixels: number | null;
  distance_meters: number | null;
}

export interface PaginatedEventsResponse {
  items: InteractionEvent[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface ChartsPayload {
  has_data: boolean;
  timeline: Array<{
    bucket: string;
    t_start: number;
    bull_entries: number;
    active_tamers: number;
    interactions: number;
    safety_flags: number;
  }>;
  bull_interaction_counts: Array<{
    bull_id: string;
    interactions: number;
    unique_tamers: number;
    duration_seconds: number;
  }>;
  anatomical_distribution: Array<{ region: string; count: number }>;
  duration_distribution: Array<{ range: string; count: number }>;
  confidence_distribution: Array<{ range: string; count: number }>;
}

export type PredictedWinnerResult =
  | "Tamer Likely Won"
  | "Bull Likely Won"
  | "Tamer Disqualified"
  | "Manual Review Required";

export type JudgeVerifiedStatus = "unverified" | "approved" | "overridden";

export interface TamerAttemptEvaluation {
  tamer_id: string;
  hold_start_seconds: number;
  hold_end_seconds: number;
  holding_duration_seconds: number;
  hump_hold_verified: boolean;
  distance_travelled_pixels: number;
  distance_travelled_meters: number | null;
  jumps_during_hold: number;
  winning_criteria_satisfied: string[];
  rule_violations: string[];
  attempt_status: "winning_candidate" | "unsuccessful" | "disqualified" | "uncertain";
  confidence: number;
  event_ids: string[];
  screenshots: string[];
}

export interface WinnerAnalysisResult {
  bull_id: string;
  session_id: string;
  bull_breed?: string | null;
  bull_breed_confidence?: number | null;
  associated_tamer_id: string | null;
  observed_holding_duration_seconds: number;
  distance_travelled_meters: number | null;
  distance_travelled_pixels: number;
  calibration_available: boolean;
  observed_bull_jump_count: number;
  hold_jump_count: number;
  jump_timestamps: number[];
  winning_criteria_satisfied: string[];
  rule_violations: string[];
  predicted_result: PredictedWinnerResult;
  uncertain: boolean;
  uncertainty_reasons: string[];
  ai_confidence: number;
  provisional: boolean;
  judge_verified_status: JudgeVerifiedStatus;
  judge_override_result: PredictedWinnerResult | null;
  judge_note: string | null;
  evidence_start_seconds: number;
  evidence_end_seconds: number;
  evidence_screenshots: string[];
  evidence_clip_path: string | null;
  attempt_evaluations: TamerAttemptEvaluation[];
}
