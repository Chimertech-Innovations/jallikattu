import { AnalysisConfiguration, ArenaConfiguration, OverlayPreferences } from "@/types/api";

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || Number.isNaN(seconds)) return "—";
  const total = Math.max(0, seconds);
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hrs > 0) {
    return `${hrs}h ${mins.toString().padStart(2, "0")}m ${Math.floor(secs).toString().padStart(2, "0")}s`;
  }
  return `${mins.toString().padStart(2, "0")}:${secs.toFixed(1).padStart(4, "0")}`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  if (mb < 1024) return `${mb.toFixed(1)} MB`;
  return `${(mb / 1024).toFixed(2)} GB`;
}

export function statusBadgeClass(status: string): string {
  switch (status) {
    case "completed":
    case "confirmed":
      return "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30";
    case "running":
    case "queued":
      return "bg-blue-500/15 text-blue-700 dark:text-blue-300 border-blue-500/30";
    case "paused":
    case "uncertain":
    case "pending":
      return "bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30";
    case "failed":
    case "rejected":
    case "cancelled":
      return "bg-red-500/15 text-red-700 dark:text-red-300 border-red-500/30";
    default:
      return "bg-slate-500/15 text-slate-700 dark:text-slate-300 border-slate-500/30";
  }
}

export function defaultArenaConfiguration(): ArenaConfiguration {
  return {
    arena_roi: null,
    entry_line: null,
    exit_line: null,
    spectator_exclusions: [],
    logo_exclusions: [],
    calibration: {
      enabled: false,
      point_a: null,
      point_b: null,
      real_distance_meters: null,
    },
  };
}

export function defaultOverlayPreferences(): OverlayPreferences {
  return {
    mode: "detailed",
    show_bull_boxes: true,
    show_tamer_boxes: true,
    show_bull_ids: true,
    show_tamer_ids: true,
    show_skeleton: true,
    show_left_wrist: true,
    show_right_wrist: true,
    show_hump: true,
    show_horn: true,
    show_tail: true,
    show_hind_legs: true,
    show_confidence: true,
    show_arena_boundaries: true,
    show_counting_lines: true,
    show_interactions: true,
  };
}

export function defaultAnalysisConfiguration(): AnalysisConfiguration {
  return {
    preset: "fast",
    device: "auto",
    tracker: "bytetrack",
    object_model_name: "yolov8n.pt",
    pose_model_name: "yolov8n-pose.pt",
    anatomy_model_name: "best.pt",
    foul_model_name: "foul_model.pt",
    object_conf: 0.35,
    pose_conf: 0.35,
    anatomy_conf: 0.3,
    foul_conf: 0.35,
    inference_fps: 2,
    processing_resolution: 416,
    save_frame_detections: false,
    generate_annotated_video: false,
    arena: defaultArenaConfiguration(),
    overlays: defaultOverlayPreferences(),
  };
}
