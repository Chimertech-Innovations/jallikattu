import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Film,
  Trash2,
  Upload,
} from "lucide-react";
import {
  ModelsStatusResponse,
  SessionMetadata,
  SystemInfoResponse,
  VideoMetadata,
} from "@/types/api";
import { extractErrorMessage, sessionsApi, systemApi, videosApi } from "@/services/apiClient";
import { Badge, Button, Card, CardHeader, EmptyState, StatCard } from "@/components/ui";
import { formatDuration, statusBadgeClass } from "@/utils/format";

export function DashboardPage() {
  const [videos, setVideos] = useState<VideoMetadata[]>([]);
  const [sessions, setSessions] = useState<SessionMetadata[]>([]);
  const [models, setModels] = useState<ModelsStatusResponse | null>(null);
  const [sysInfo, setSysInfo] = useState<SystemInfoResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = async () => {
    try {
      setError(null);
      const [v, s, m, sys] = await Promise.all([
        videosApi.list(),
        sessionsApi.list(),
        systemApi.models(),
        systemApi.systemInfo(),
      ]);
      setVideos(v);
      setSessions(s);
      setModels(m);
      setSysInfo(sys);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const completedSessions = sessions.filter((s) => s.status === "completed");
  const activeJobs = sessions.filter((s) => s.status === "running" || s.status === "paused");
  const totalAnalysedDuration = completedSessions.reduce(
    (acc, s) => acc + (s.duration_seconds || 0),
    0
  );
  const totalUniqueBulls = completedSessions.reduce(
    (acc, s) => acc + (s.summary?.unique_bulls || 0),
    0
  );
  const totalInteractions = completedSessions.reduce(
    (acc, s) => acc + (s.summary?.interaction_events || 0),
    0
  );

  const handleDeleteSession = async (sessionId: string) => {
    try {
      await sessionsApi.delete(sessionId);
      await loadData();
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Jallikattu AI Analytics Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Offline multi-object tracking, human wrist pose, and bull anatomy contact analytics.
          </p>
        </div>
        <Link to="/upload">
          <Button>
            <Upload className="h-4 w-4" />
            Upload New Video
          </Button>
        </Link>
      </div>

      {error && (
        <div className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-900/50 dark:bg-red-950/40 dark:text-red-300">
          {error}
        </div>
      )}

      {models && !models.anatomy_available && (
        <div className="flex items-start gap-3 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-800 dark:border-amber-800/50 dark:bg-amber-950/30 dark:text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <div>
            <strong>Custom Bull Anatomy Model Not Loaded:</strong>{" "}
            <code>models/best.pt</code> is currently absent. General object detection and human pose
            estimation remain active, while hump/horn/tail/hind-leg anatomical analysis is
            unavailable until you place or upload <code>best.pt</code> in Settings.
          </div>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
        <StatCard label="Uploaded Videos" value={videos.length} accent="default" />
        <StatCard
          label="Completed Sessions"
          value={completedSessions.length}
          subtext={`${activeJobs.length} active/paused`}
          accent="emerald"
        />
        <StatCard
          label="Analysed Duration"
          value={formatDuration(totalAnalysedDuration)}
          accent="blue"
        />
        <StatCard
          label="Tracked Bulls (Sessions)"
          value={totalUniqueBulls}
          subtext="Session-scoped counts"
          accent="emerald"
        />
        <StatCard
          label="Interaction Events"
          value={totalInteractions}
          accent="amber"
        />
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader
            title="Recent Analysis Sessions"
            subtitle="Click any session to open the analysis workspace"
          />
          <div className="p-4">
            {loading ? (
              <p className="text-sm text-slate-500">Loading sessions...</p>
            ) : sessions.length === 0 ? (
              <EmptyState
                title="No analysis sessions yet"
                description="Upload a Jallikattu video clip or full event recording to create your first analysis session."
                action={
                  <Link to="/upload">
                    <Button size="sm">Upload Video</Button>
                  </Link>
                }
              />
            ) : (
              <div className="divide-y divide-slate-100 dark:divide-slate-800">
                {sessions.map((s) => (
                  <div
                    key={s.session_id}
                    className="flex flex-wrap items-center justify-between gap-3 py-3 first:pt-0 last:pb-0"
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <Link
                          to={`/sessions/${s.session_id}`}
                          className="font-semibold text-slate-900 hover:text-emerald-600 dark:text-white dark:hover:text-emerald-400"
                        >
                          {s.session_id}
                        </Link>
                        <Badge className={statusBadgeClass(s.status)}>{s.status}</Badge>
                      </div>
                      <p className="truncate text-xs text-slate-500 dark:text-slate-400">
                        <Film className="mr-1 inline h-3 w-3" />
                        {s.video_name} • {formatDuration(s.duration_seconds)} • Bulls:{" "}
                        {s.summary?.unique_bulls ?? 0} • Tamers: {s.summary?.unique_tamers ?? 0} •
                        Events: {s.summary?.interaction_events ?? 0}
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                      <Link to={`/sessions/${s.session_id}`}>
                        <Button size="sm" variant="outline">
                          Open <ArrowRight className="h-3.5 w-3.5" />
                        </Button>
                      </Link>
                      <button
                        type="button"
                        onClick={() => handleDeleteSession(s.session_id)}
                        className="rounded-lg p-1.5 text-slate-400 hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/40"
                        title="Delete session"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader title="Model Availability" subtitle="YOLOv8 inference status" />
            <div className="space-y-3 p-4 text-xs">
              {models ? (
                [models.object_model, models.pose_model, models.anatomy_model].map((m) => (
                  <div
                    key={m.role}
                    className="flex items-start justify-between gap-2 rounded-lg border border-slate-200 p-2.5 dark:border-slate-800"
                  >
                    <div>
                      <div className="font-semibold capitalize text-slate-900 dark:text-slate-100">
                        {m.role}: {m.name}
                      </div>
                      <div className="text-slate-500 dark:text-slate-400">{m.description}</div>
                    </div>
                    {m.available ? (
                      <Badge className="bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30 shrink-0">
                        <CheckCircle2 className="mr-1 h-3 w-3" /> Ready
                      </Badge>
                    ) : (
                      <Badge className="bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/30 shrink-0">
                        Missing
                      </Badge>
                    )}
                  </div>
                ))
              ) : (
                <p className="text-slate-500">Checking models...</p>
              )}
            </div>
          </Card>

          <Card>
            <CardHeader title="Compute & Processing Jobs" subtitle="Local hardware capabilities" />
            <div className="space-y-2 p-4 text-xs">
              {sysInfo ? (
                <>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Device</span>
                    <span className="font-medium">
                      {sysInfo.cuda_available
                        ? `CUDA (${sysInfo.gpu_name}, ${sysInfo.gpu_memory_gb} GB)`
                        : `CPU (${sysInfo.cpu_count} threads)`}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">RAM Available</span>
                    <span className="font-medium">
                      {sysInfo.ram_available_gb} / {sysInfo.ram_total_gb} GB
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Disk Free</span>
                    <span className="font-medium">{sysInfo.disk_free_gb} GB</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">FFmpeg</span>
                    <span className="font-medium">
                      {sysInfo.ffmpeg_available ? "Available (H.264)" : "Fallback OpenCV"}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-500">Active Job</span>
                    <span className="font-medium text-blue-600 dark:text-blue-400">
                      {sysInfo.active_job_session_id ? (
                        <>
                          <Activity className="mr-1 inline h-3 w-3 animate-pulse" />
                          {sysInfo.active_job_session_id}
                        </>
                      ) : (
                        "Idle"
                      )}
                    </span>
                  </div>
                </>
              ) : (
                <p className="text-slate-500">Loading hardware diagnostics...</p>
              )}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
