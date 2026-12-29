import axios from "axios";
import {
  AnalysisConfiguration,
  BullRecord,
  ChartsPayload,
  EventReviewStatus,
  InteractionEvent,
  ModelsStatusResponse,
  PaginatedEventsResponse,
  ProgressState,
  SessionDetailResponse,
  SessionMetadata,
  SessionSummary,
  SystemInfoResponse,
  TamerRecord,
  VideoMetadata,
  WinnerAnalysisResult,
  PredictedWinnerResult,
  JudgeVerifiedStatus,
} from "@/types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");

export const api = axios.create({
  baseURL: `${API_BASE}/api`,
  timeout: 60_000,
});

export function extractErrorMessage(err: unknown): string {
  if (axios.isAxiosError(err)) {
    const detail = err.response?.data?.detail;
    if (typeof detail === "string") return detail;
    if (err.message) return err.message;
  }
  if (err instanceof Error) return err.message;
  return "An unexpected error occurred.";
}

export const systemApi = {
  health: () => api.get("/health").then((r) => r.data),
  models: () => api.get<ModelsStatusResponse>("/models").then((r) => r.data),
  systemInfo: () => api.get<SystemInfoResponse>("/system/info").then((r) => r.data),
  storageStats: () => api.get("/storage/stats").then((r) => r.data),
  uploadCustomModel: (file: File, targetRole: string) => {
    const form = new FormData();
    form.append("file", file);
    form.append("target_role", targetRole);
    return api.post("/models/upload", form, { timeout: 300_000 }).then((r) => r.data);
  },
};

export const videosApi = {
  list: () => api.get<VideoMetadata[]>("/videos").then((r) => r.data),
  get: (videoId: string) => api.get<VideoMetadata>(`/videos/${videoId}`).then((r) => r.data),
  delete: (videoId: string) => api.delete(`/videos/${videoId}`).then((r) => r.data),
  upload: (file: File, onProgress?: (pct: number) => void, signal?: AbortSignal) => {
    const form = new FormData();
    form.append("file", file);
    return api
      .post<VideoMetadata>("/videos/upload", form, {
        timeout: 0,
        signal,
        onUploadProgress: (evt) => {
          if (evt.total && onProgress) {
            onProgress(Math.round((evt.loaded / evt.total) * 100));
          }
        },
      })
      .then((r) => r.data);
  },
  thumbnailUrl: (videoId: string) => `${API_BASE}/api/videos/${videoId}/thumbnail`,
  streamUrl: (videoId: string) => `${API_BASE}/api/videos/${videoId}/stream`,
};

export const sessionsApi = {
  list: () => api.get<SessionMetadata[]>("/sessions").then((r) => r.data),
  get: (sessionId: string) =>
    api.get<SessionDetailResponse>(`/sessions/${sessionId}`).then((r) => r.data),
  create: (video_id: string, configuration: AnalysisConfiguration) =>
    api.post<SessionDetailResponse>("/sessions", { video_id, configuration }).then((r) => r.data),
  delete: (sessionId: string) => api.delete(`/sessions/${sessionId}`).then((r) => r.data),
  updateConfiguration: (sessionId: string, configuration: AnalysisConfiguration) =>
    api
      .put<AnalysisConfiguration>(`/sessions/${sessionId}/configuration`, configuration)
      .then((r) => r.data),
  start: (sessionId: string) => api.post(`/sessions/${sessionId}/start`).then((r) => r.data),
  pause: (sessionId: string) => api.post(`/sessions/${sessionId}/pause`).then((r) => r.data),
  resume: (sessionId: string) => api.post(`/sessions/${sessionId}/resume`).then((r) => r.data),
  cancel: (sessionId: string) => api.post(`/sessions/${sessionId}/cancel`).then((r) => r.data),
  progress: (sessionId: string) =>
    api.get<ProgressState>(`/sessions/${sessionId}/progress`).then((r) => r.data),
  summary: (sessionId: string) =>
    api.get<SessionSummary>(`/sessions/${sessionId}/summary`).then((r) => r.data),
  bulls: (sessionId: string) =>
    api.get<BullRecord[]>(`/sessions/${sessionId}/bulls`).then((r) => r.data),
  bullDetail: (sessionId: string, bullId: string) =>
    api
      .get<{ bull: BullRecord; events: InteractionEvent[] }>(
        `/sessions/${session_id_safe(sessionId)}/bulls/${bullId}`
      )
      .then((r) => r.data),
  tamers: (sessionId: string) =>
    api.get<TamerRecord[]>(`/sessions/${sessionId}/tamers`).then((r) => r.data),
  tamerDetail: (sessionId: string, tamerId: string) =>
    api
      .get<{ tamer: TamerRecord; events: InteractionEvent[] }>(
        `/sessions/${session_id_safe(sessionId)}/tamers/${tamerId}`
      )
      .then((r) => r.data),
  events: (
    sessionId: string,
    params: {
      bull_id?: string;
      tamer_id?: string;
      event_type?: string;
      action_label?: string;
      review_status?: string;
      safety_only?: boolean;
      foul_only?: boolean;
      min_confidence?: number;
      start_time?: number;
      end_time?: number;
      page?: number;
      page_size?: number;
    } = {}
  ) =>
    api
      .get<PaginatedEventsResponse>(`/sessions/${sessionId}/events`, { params })
      .then((r) => r.data),
  reviewEvent: (
    eventId: string,
    review_status: EventReviewStatus,
    review_note?: string,
    sessionId?: string
  ) =>
    api
      .patch<InteractionEvent>(
        `/events/${eventId}/review`,
        { review_status, review_note },
        { params: sessionId ? { session_id: sessionId } : undefined }
      )
      .then((r) => r.data),
  charts: (sessionId: string) =>
    api.get<ChartsPayload>(`/sessions/${sessionId}/charts`).then((r) => r.data),
  annotatedVideoUrl: (sessionId: string) =>
    `${API_BASE}/api/sessions/${sessionId}/annotated-video`,
  assetUrl: (sessionId: string, filePath: string | null) => {
    if (!filePath) return null;
    const parts = filePath.replace(/\\/g, "/").split("/");
    const filename = parts[parts.length - 1];
    return `${API_BASE}/api/sessions/${sessionId}/assets/${encodeURIComponent(filename)}`;
  },
  clipUrl: (sessionId: string, filePath: string | null) => {
    if (!filePath) return null;
    const parts = filePath.replace(/\\/g, "/").split("/");
    const filename = parts[parts.length - 1];
    return `${API_BASE}/api/sessions/${sessionId}/clips/${encodeURIComponent(filename)}`;
  },
  winners: (sessionId: string) =>
    api.get<WinnerAnalysisResult[]>(`/sessions/${sessionId}/winners`).then((r) => r.data),
  verifyWinner: (
    sessionId: string,
    bullId: string,
    payload: {
      judge_verified_status: JudgeVerifiedStatus;
      judge_override_result?: PredictedWinnerResult | null;
      judge_note?: string;
    }
  ) =>
    api
      .patch<WinnerAnalysisResult>(`/sessions/${sessionId}/winners/${bullId}/verify`, payload)
      .then((r) => r.data),
  exportCsvUrl: (sessionId: string) => `${API_BASE}/api/sessions/${sessionId}/export/csv`,
  exportThresholdCsvUrl: (sessionId: string) =>
    `${API_BASE}/api/sessions/${sessionId}/export/threshold-csv`,
  exportXlsxUrl: (sessionId: string) => `${API_BASE}/api/sessions/${sessionId}/export/xlsx`,
  exportJsonUrl: (sessionId: string) => `${API_BASE}/api/sessions/${sessionId}/export/json`,
};

function session_id_safe(id: string): string {
  return encodeURIComponent(id);
}
