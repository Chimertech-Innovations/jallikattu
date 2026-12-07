import React, { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  AlertTriangle,
  Award,
  Film,
  Pause,
  Play,
  RotateCcw,
  Save,
  ShieldAlert,
  Square,
  Wifi,
  WifiOff,
} from "lucide-react";
import {
  AnalysisConfiguration,
  BullRecord,
  ChartsPayload,
  InteractionEvent,
  OverlayPreferences,
  ProgressState,
  SessionDetailResponse,
  WinnerAnalysisResult,
} from "@/types/api";
import { extractErrorMessage, sessionsApi, videosApi } from "@/services/apiClient";
import { useSessionProgressWs } from "@/hooks/useSessionProgressWs";
import { useAppStore } from "@/stores/appStore";
import { Badge, Button, Card, CardHeader, StatCard } from "@/components/ui";
import { VideoPlayerPanel } from "@/components/VideoPlayerPanel";
import { ArenaConfigEditor } from "@/components/ArenaConfigEditor";
import { SessionCharts } from "@/components/SessionCharts";
import { formatDuration, statusBadgeClass } from "@/utils/format";

export function AnalysisWorkspacePage() {
  const { sessionId } = useParams<{ sessionId: string }>();
  const { seekRequest, clearSeekRequest } = useAppStore();

  const [detail, setDetail] = useState<SessionDetailResponse | null>(null);
  const [config, setConfig] = useState<AnalysisConfiguration | null>(null);
  const [bulls, setBulls] = useState<BullRecord[]>([]);
  const [events, setEvents] = useState<InteractionEvent[]>([]);
  const [holdingEvents, setHoldingEvents] = useState<InteractionEvent[]>([]);
  const [foulEvents, setFoulEvents] = useState<InteractionEvent[]>([]);
  const [winners, setWinners] = useState<WinnerAnalysisResult[]>([]);
  const [charts, setCharts] = useState<ChartsPayload | null>(null);
  const [seekTimestamp, setSeekTimestamp] = useState<number | null>(null);
  const [playingClipId, setPlayingClipId] = useState<string | null>(null);
  const [leftTab, setLeftTab] = useState<"controls" | "overlays" | "arena">("controls");
  const [error, setError] = useState<string | null>(null);
  const [savingCfg, setSavingCfg] = useState(false);

  const isRunningOrPaused =
    detail?.metadata.status === "running" ||
    detail?.metadata.status === "paused" ||
    detail?.metadata.status === "queued";

  const { progress: wsProgress, connected: wsConnected } = useSessionProgressWs(
    sessionId,
    Boolean(sessionId && isRunningOrPaused)
  );

  const loadSessionData = async () => {
    if (!sessionId) return;
    try {
      setError(null);
      const [det, bullsResp, evResp, holdResp, foulResp, ch, winResp] = await Promise.all([
        sessionsApi.get(sessionId),
        sessionsApi.bulls(sessionId),
        sessionsApi.events(sessionId, { page: 1, page_size: 200 }),
        sessionsApi.events(sessionId, {
          foul_only: false,
          page: 1,
          page_size: 2000,
        }),
        sessionsApi.events(sessionId, { foul_only: true, page: 1, page_size: 2000 }),
        sessionsApi.charts(sessionId),
        sessionsApi.winners(sessionId).catch(() => []),
      ]);
      setDetail(det);
      setConfig(det.configuration);
      setBulls(bullsResp);
      setEvents(evResp.items);
      setHoldingEvents(holdResp.items);
      setFoulEvents(foulResp.items);
      setCharts(ch);
      setWinners(winResp);
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  useEffect(() => {
    loadSessionData();
  }, [sessionId]);

  useEffect(() => {
    if (seekRequest && seekRequest.sessionId === sessionId) {
      setSeekTimestamp(seekRequest.timestamp);
      clearSeekRequest();
    }
  }, [seekRequest, sessionId, clearSeekRequest]);

  // Reload full session analytics once WebSocket announces completion/cancellation/failure,
  // and refresh partial results periodically during long runs.
  useEffect(() => {
    if (!wsProgress) return;
    if (
      ["completed", "cancelled", "failed"].includes(wsProgress.status) &&
      detail?.metadata.status !== wsProgress.status
    ) {
      loadSessionData();
    }
  }, [wsProgress?.status]);

  useEffect(() => {
    if (!sessionId || !isRunningOrPaused) return;
    const timer = window.setInterval(() => {
      loadSessionData();
    }, 8000);
    return () => window.clearInterval(timer);
  }, [sessionId, isRunningOrPaused]);

  if (!sessionId) return null;

  const activeProgress: ProgressState | null = wsProgress || detail?.progress || null;
  const meta = detail?.metadata;
  const summary = meta?.summary;

  const handleSaveConfig = async () => {
    if (!config) return;
    setSavingCfg(true);
    try {
      const updated = await sessionsApi.updateConfiguration(sessionId, config);
      setConfig(updated);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setSavingCfg(false);
    }
  };

  const handleJobAction = async (action: "start" | "pause" | "resume" | "cancel") => {
    try {
      setError(null);
      if (action === "start" && config) {
        await sessionsApi.updateConfiguration(sessionId, config);
        await sessionsApi.start(sessionId);
      } else if (action === "pause") {
        await sessionsApi.pause(sessionId);
      } else if (action === "resume") {
        await sessionsApi.resume(sessionId);
      } else if (action === "cancel") {
        await sessionsApi.cancel(sessionId);
      }
      await loadSessionData();
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const toggleOverlay = (key: keyof OverlayPreferences) => {
    if (!config) return;
    setConfig({
      ...config,
      overlays: {
        ...config.overlays,
        [key]: !config.overlays[key],
      },
    });
  };

  return (
    <div className="space-y-6">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-xl font-bold tracking-tight text-slate-900 dark:text-white">
              Session {sessionId}
            </h1>
            {meta && <Badge className={statusBadgeClass(activeProgress?.status || meta.status)}>
              {activeProgress?.status || meta.status}
            </Badge>}
            {isRunningOrPaused && (
              <span className="inline-flex items-center gap-1 text-xs text-slate-500">
                {wsConnected ? (
                  <Wifi className="h-3.5 w-3.5 text-emerald-500" />
                ) : (
                  <WifiOff className="h-3.5 w-3.5 text-amber-500" />
                )}
                Live
              </span>
            )}
          </div>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            {meta?.video_name} • {meta?.width}×{meta?.height} • {meta?.fps} FPS •{" "}
            {formatDuration(meta?.duration_seconds)}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {activeProgress?.status === "running" ? (
            <>
              <Button variant="outline" size="sm" onClick={() => handleJobAction("pause")}>
                <Pause className="h-3.5 w-3.5" /> Pause
              </Button>
              <Button variant="danger" size="sm" onClick={() => handleJobAction("cancel")}>
                <Square className="h-3.5 w-3.5" /> Cancel
              </Button>
            </>
          ) : activeProgress?.status === "paused" ? (
            <>
              <Button size="sm" onClick={() => handleJobAction("resume")}>
                <Play className="h-3.5 w-3.5" /> Resume
              </Button>
              <Button variant="danger" size="sm" onClick={() => handleJobAction("cancel")}>
                <Square className="h-3.5 w-3.5" /> Cancel
              </Button>
            </>
          ) : (
            <Button size="sm" onClick={() => handleJobAction("start")}>
              <RotateCcw className="h-3.5 w-3.5" />{" "}
              {meta?.status === "created" ? "Start Analysis" : "Re-run Analysis"}
            </Button>
          )}
          <Link to={`/sessions/${sessionId}/winners`}>
            <Button variant="outline" size="sm">
              <Award className="h-3.5 w-3.5" /> Winner Analysis
            </Button>
          </Link>
          <Link to={`/sessions/${sessionId}/reports`}>
            <Button variant="outline" size="sm">
              Reports
            </Button>
          </Link>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-900/50 dark:bg-red-950/40 dark:text-red-300">
          {error}
        </div>
      )}

      {meta && !meta.anatomy_available && (
        <div className="flex items-center gap-2.5 rounded-xl border border-amber-300 bg-amber-50 px-4 py-2.5 text-xs text-amber-800 dark:border-amber-800/50 dark:bg-amber-950/30 dark:text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>
            Custom anatomy model (<code>models/best.pt</code>) unavailable — running general cattle
            &amp; human wrist pose analysis only.
          </span>
        </div>
      )}

      {/* Progress Banner when active or errored */}
      {activeProgress && (activeProgress.status === "running" || activeProgress.status === "paused" || activeProgress.error_message) && (
        <Card className="p-4">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="font-semibold">
              Stage: <span className="text-emerald-600">{activeProgress.stage}</span> • Device:{" "}
              {activeProgress.device_used}
            </div>
            <div className="font-mono text-slate-600 dark:text-slate-300">
              Frame {activeProgress.processed_frames}/{activeProgress.total_frames} (
              {activeProgress.progress_percent.toFixed(1)}%) • {activeProgress.processing_fps} FPS •
              Elapsed {activeProgress.elapsed_seconds}s
              {activeProgress.estimated_remaining_seconds != null &&
                ` • ETA ${activeProgress.estimated_remaining_seconds}s`}
            </div>
          </div>
          <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
            <div
              className="h-full bg-emerald-600 transition-all"
              style={{ width: `${activeProgress.progress_percent}%` }}
            />
          </div>
          {activeProgress.error_message && (
            <p className="mt-2 text-xs text-red-600 dark:text-red-400">
              {activeProgress.error_message}
            </p>
          )}
        </Card>
      )}

      {/* Three-part Desktop Workspace */}
      <div className="grid gap-5 xl:grid-cols-12">
        {/* Left Panel: Detection, Model, Tracking, Arena, Overlays */}
        <Card className="xl:col-span-3">
          <div className="flex border-b border-slate-200 text-xs font-medium dark:border-slate-800">
            {(
              [
                ["controls", "Controls"],
                ["overlays", "Overlays"],
                ["arena", "Arena"],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setLeftTab(k)}
                className={`flex-1 py-2.5 text-center transition-colors ${
                  leftTab === k
                    ? "border-b-2 border-emerald-600 text-emerald-700 dark:text-emerald-400"
                    : "text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          {config && (
            <div className="space-y-4 p-4 text-xs">
              {leftTab === "controls" && (
                <>
                  <div>
                    <label className="font-medium text-slate-600 dark:text-slate-300">
                      Tracker
                    </label>
                    <select
                      value={config.tracker}
                      onChange={(e) =>
                        setConfig({ ...config, tracker: e.target.value as "bytetrack" | "botsort" })
                      }
                      className="mt-1 w-full rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700"
                    >
                      <option value="bytetrack">ByteTrack</option>
                      <option value="botsort">BoT-SORT</option>
                    </select>
                  </div>
                  <div>
                    <label className="flex justify-between font-medium">
                      <span>Object Confidence</span>
                      <span>{config.object_conf.toFixed(2)}</span>
                    </label>
                    <input
                      type="range"
                      min={0.1}
                      max={0.9}
                      step={0.05}
                      value={config.object_conf}
                      onChange={(e) =>
                        setConfig({ ...config, object_conf: Number(e.target.value) })
                      }
                      className="mt-1 w-full accent-emerald-600"
                    />
                  </div>
                  <div>
                    <label className="flex justify-between font-medium">
                      <span>Pose Confidence</span>
                      <span>{config.pose_conf.toFixed(2)}</span>
                    </label>
                    <input
                      type="range"
                      min={0.1}
                      max={0.9}
                      step={0.05}
                      value={config.pose_conf}
                      onChange={(e) =>
                        setConfig({ ...config, pose_conf: Number(e.target.value) })
                      }
                      className="mt-1 w-full accent-emerald-600"
                    />
                  </div>
                  <div>
                    <label className="flex justify-between font-medium">
                      <span>Anatomy Confidence</span>
                      <span>{config.anatomy_conf.toFixed(2)}</span>
                    </label>
                    <input
                      type="range"
                      min={0.1}
                      max={0.9}
                      step={0.05}
                      value={config.anatomy_conf}
                      onChange={(e) =>
                        setConfig({ ...config, anatomy_conf: Number(e.target.value) })
                      }
                      className="mt-1 w-full accent-emerald-600"
                    />
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="font-medium">Inf FPS</label>
                      <input
                        type="number"
                        min={1}
                        max={60}
                        value={config.inference_fps}
                        onChange={(e) =>
                          setConfig({ ...config, inference_fps: Number(e.target.value) || 10 })
                        }
                        className="mt-1 w-full rounded border border-slate-300 bg-transparent px-2 py-1 dark:border-slate-700"
                      />
                    </div>
                    <div>
                      <label className="font-medium">Resolution</label>
                      <input
                        type="number"
                        min={320}
                        max={1920}
                        step={64}
                        value={config.processing_resolution}
                        onChange={(e) =>
                          setConfig({
                            ...config,
                            processing_resolution: Number(e.target.value) || 960,
                          })
                        }
                        className="mt-1 w-full rounded border border-slate-300 bg-transparent px-2 py-1 dark:border-slate-700"
                      />
                    </div>
                  </div>
                </>
              )}

              {leftTab === "overlays" && (
                <div className="space-y-2">
                  <div className="flex items-center justify-between pb-1">
                    <span className="font-medium">Viewing Mode</span>
                    <select
                      value={config.overlays.mode}
                      onChange={(e) =>
                        setConfig({
                          ...config,
                          overlays: {
                            ...config.overlays,
                            mode: e.target.value as "simplified" | "detailed",
                          },
                        })
                      }
                      className="rounded border border-slate-300 bg-transparent px-2 py-1 dark:border-slate-700"
                    >
                      <option value="simplified">Simplified</option>
                      <option value="detailed">Detailed Engineering</option>
                    </select>
                  </div>
                  {(
                    [
                      ["show_bull_boxes", "Bull Bounding Boxes"],
                      ["show_tamer_boxes", "Tamer Bounding Boxes"],
                      ["show_bull_ids", "Bull IDs"],
                      ["show_tamer_ids", "Tamer IDs"],
                      ["show_skeleton", "Human Skeleton"],
                      ["show_left_wrist", "Left Wrist (Cyan)"],
                      ["show_right_wrist", "Right Wrist (Amber)"],
                      ["show_hump", "Hump Detections"],
                      ["show_horn", "Horn Detections"],
                      ["show_tail", "Tail Detections"],
                      ["show_hind_legs", "Hind-Leg Detections"],
                      ["show_confidence", "Confidence Scores"],
                      ["show_arena_boundaries", "Arena Boundaries"],
                      ["show_counting_lines", "Entry / Exit Lines"],
                      ["show_interactions", "Interaction Indicators"],
                    ] as Array<[keyof OverlayPreferences, string]>
                  ).map(([key, label]) => (
                    <label key={key} className="flex items-center justify-between">
                      <span>{label}</span>
                      <input
                        type="checkbox"
                        checked={Boolean(config.overlays[key])}
                        onChange={() => toggleOverlay(key)}
                      />
                    </label>
                  ))}
                </div>
              )}

              {leftTab === "arena" && meta && (
                <ArenaConfigEditor
                  thumbnailUrl={videosApi.thumbnailUrl(meta.video_id)}
                  arena={config.arena}
                  onChange={(arena) => setConfig({ ...config, arena })}
                  compact
                />
              )}

              <Button
                variant="outline"
                size="sm"
                className="w-full"
                onClick={handleSaveConfig}
                disabled={savingCfg}
              >
                <Save className="h-3.5 w-3.5" />
                {savingCfg ? "Saving..." : "Save Configuration"}
              </Button>
            </div>
          )}
        </Card>

        {/* Centre Panel: Video Player */}
        <Card className="p-4 xl:col-span-6">
          {meta ? (
            <VideoPlayerPanel
              originalUrl={videosApi.streamUrl(meta.video_id)}
              annotatedUrl={
                meta.annotated_video_path ? sessionsApi.annotatedVideoUrl(sessionId) : null
              }
              fps={meta.fps}
              durationSeconds={meta.duration_seconds}
              events={events}
              seekTimestamp={seekTimestamp}
            />
          ) : (
            <p className="text-sm text-slate-500">Loading video player...</p>
          )}
        </Card>

        {/* Right Panel: Live Frame & Session Statistics */}
        <Card className="xl:col-span-3">
          <CardHeader title="Frame & Tracking Stats" subtitle="Real observed telemetry" />
          <div className="space-y-4 p-4 text-xs">
            <div className="grid grid-cols-2 gap-2">
              <div className="rounded-lg bg-slate-100 p-2.5 dark:bg-slate-800">
                <div className="text-slate-500">Unique Bulls</div>
                <div className="text-lg font-bold text-emerald-600">
                  {activeProgress?.current_frame_stats?.unique_bulls_so_far ??
                    summary?.unique_bulls ??
                    0}
                </div>
              </div>
              <div className="rounded-lg bg-slate-100 p-2.5 dark:bg-slate-800">
                <div className="text-slate-500">Unique Tamers</div>
                <div className="text-lg font-bold text-blue-600">
                  {activeProgress?.current_frame_stats?.unique_tamers_so_far ??
                    summary?.unique_tamers ??
                    0}
                </div>
              </div>
              <div className="rounded-lg bg-slate-100 p-2.5 dark:bg-slate-800">
                <div className="text-slate-500">Bull Entries</div>
                <div className="text-lg font-bold">
                  {activeProgress?.current_frame_stats?.bull_entries_so_far ??
                    summary?.bull_entry_count ??
                    0}
                </div>
              </div>
              <div className="rounded-lg bg-slate-100 p-2.5 dark:bg-slate-800">
                <div className="text-slate-500">Safety Flags</div>
                <div className="text-lg font-bold text-red-600">
                  {summary?.safety_review_flags ?? 0}
                </div>
              </div>
            </div>

            <div>
              <div className="mb-1.5 font-semibold text-slate-700 dark:text-slate-300">
                Active Bull IDs
              </div>
              <div className="flex flex-wrap gap-1">
                {(activeProgress?.active_bulls ?? []).length > 0 ? (
                  activeProgress!.active_bulls.map((id) => (
                    <Badge
                      key={id}
                      className="border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                    >
                      {id}
                    </Badge>
                  ))
                ) : (
                  <span className="text-slate-400">None in current frame</span>
                )}
              </div>
            </div>

            <div>
              <div className="mb-1.5 font-semibold text-slate-700 dark:text-slate-300">
                Active Tamer IDs
              </div>
              <div className="flex flex-wrap gap-1">
                {(activeProgress?.active_tamers ?? []).length > 0 ? (
                  activeProgress!.active_tamers.map((id) => (
                    <Badge
                      key={id}
                      className="border-blue-500/30 bg-blue-500/15 text-blue-700 dark:text-blue-300"
                    >
                      {id}
                    </Badge>
                  ))
                ) : (
                  <span className="text-slate-400">None in current frame</span>
                )}
              </div>
            </div>

            <div>
              <div className="mb-1.5 font-semibold text-slate-700 dark:text-slate-300">
                Recent Interaction Events
              </div>
              <div className="max-h-56 space-y-1.5 overflow-y-auto">
                {(events.length > 0 ? events.slice(-6).reverse() : activeProgress?.recent_events || []).length > 0 ? (
                  (events.length > 0 ? events.slice(-6).reverse() : activeProgress?.recent_events || []).map(
                    (ev: any, idx: number) => (
                      <button
                        key={ev.event_id || idx}
                        type="button"
                        onClick={() => setSeekTimestamp(ev.start_seconds ?? 0)}
                        className="w-full rounded-lg border border-slate-200 p-2 text-left hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800"
                      >
                        <div className="flex justify-between font-medium">
                          <span>
                            {ev.bull_id} ↔ {ev.tamer_id}
                          </span>
                          <span className="font-mono text-slate-500">
                            {Number(ev.start_seconds || 0).toFixed(1)}s
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-500">
                          {ev.anatomical_region || ev.event_type} • conf{" "}
                          {ev.confidence != null ? Number(ev.confidence).toFixed(2) : "—"}
                        </div>
                      </button>
                    )
                  )
                ) : (
                  <p className="text-slate-400">No interaction events yet.</p>
                )}
              </div>
            </div>
          </div>
        </Card>
      </div>

      {/* 4 Core Jallikattu Detection Categories */}
      {summary && (
        <Card className="p-4">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Detection Categories
            </h3>
            <span className="text-xs text-slate-500">
              Normal models active now • Custom Foul &amp; Horn models attachable in{" "}
              <Link to="/settings" className="text-emerald-600 hover:underline">
                Settings
              </Link>
            </span>
          </div>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-emerald-700 dark:text-emerald-300">
                  1. Bull Detection
                </span>
                <Badge className="border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                  Normal Model Active
                </Badge>
              </div>
              <div className="mt-2 text-2xl font-bold">{summary.unique_bulls}</div>
              <div className="text-[11px] text-slate-500">Unique bull(s) tracked</div>
            </div>

            <div className="rounded-lg border border-blue-500/30 bg-blue-500/5 p-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-blue-700 dark:text-blue-300">
                  2. Tamer Holding Bull
                </span>
                <Badge className="border-blue-500/30 bg-blue-500/15 text-blue-700 dark:text-blue-300">
                  Normal Model Active
                </Badge>
              </div>
              <div className="mt-2 text-2xl font-bold">{summary.holding_actions ?? 0}</div>
              <div className="text-[11px] text-slate-500">
                Sustained holding actions ({summary.total_interaction_duration_seconds.toFixed(1)}s)
              </div>
            </div>

            <div className="rounded-lg border border-amber-500/30 bg-amber-500/5 p-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-amber-700 dark:text-amber-300">
                  3. Foul Detection
                </span>
                <Badge
                  className={
                    summary.foul_available
                      ? "border-emerald-500/30 bg-emerald-500/15 text-emerald-700"
                      : "border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300"
                  }
                >
                  {summary.foul_available ? "Model Active" : "Attach Model Later"}
                </Badge>
              </div>
              <div className="mt-2 text-2xl font-bold">
                {summary.foul_available ? (summary.foul_detections ?? 0) : "Pending"}
              </div>
              <div className="text-[11px] text-slate-500">
                {summary.foul_available
                  ? "Horn / Tail / Hind-Leg fouls detected"
                  : "Upload foul_model.pt or rfdetr .pth in Settings"}
              </div>
            </div>

            <div className="rounded-lg border border-red-500/30 bg-red-500/5 p-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-red-700 dark:text-red-300">
                  4. Hump (Good) &amp; Horn/Tail/Leg Anatomy
                </span>
                <Badge
                  className={
                    summary.anatomy_available
                      ? "border-emerald-500/30 bg-emerald-500/15 text-emerald-700"
                      : "border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300"
                  }
                >
                  {summary.anatomy_available ? "Model Active" : "Attach Model Later"}
                </Badge>
              </div>
              <div className="mt-2 text-2xl font-bold">
                {summary.anatomy_available
                  ? `${summary.hump_contacts} Good / ${summary.horn_contacts + summary.tail_contacts + summary.hind_leg_contacts} Foul`
                  : "Pending"}
              </div>
              <div className="text-[11px] text-slate-500">
                {summary.anatomy_available
                  ? `Hump ${summary.hump_contacts} • Horn ${summary.horn_contacts} • Tail ${summary.tail_contacts} • Legs ${summary.hind_leg_contacts}`
                  : "Upload best.pt or rfdetr .pth in Settings"}
              </div>
            </div>
          </div>
        </Card>
      )}

      {/* Summary Strip */}
      {summary && (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-6">
          <StatCard
            label="Bull Holding Actions"
            value={summary.holding_actions ?? 0}
            subtext="Sustained apparent holds"
            accent="emerald"
          />
          <StatCard label="Interaction Events" value={summary.interaction_events} accent="blue" />
          <StatCard label="Unique Pairs" value={summary.unique_interaction_pairs} accent="emerald" />
          <StatCard label="Max Concurrent" value={summary.max_concurrent_interactions} accent="amber" />
          <StatCard
            label="Avg Contact Dur"
            value={`${summary.avg_interaction_duration_seconds.toFixed(1)}s`}
          />
          <StatCard label="Uncertain Events" value={summary.uncertain_events} accent="red" />
        </div>
      )}

      {/* Tracked Bulls & Holding Tamer Actions Visual Gallery */}
      {(bulls.length > 0 || holdingEvents.length > 0) && (
        <div className="grid gap-5 lg:grid-cols-2">
          <Card>
            <CardHeader
              title={`Tracked Bull(s) (${bulls.length})`}
              subtitle="Unique cattle tracked in this session"
            />
            <div className="grid gap-3 p-4 sm:grid-cols-2">
              {bulls.map((b) => {
                const thumb = sessionsApi.assetUrl(sessionId, b.thumbnail_path);
                return (
                  <button
                    key={b.bull_id}
                    type="button"
                    onClick={() => setSeekTimestamp(b.first_seen_seconds)}
                    className="overflow-hidden rounded-lg border border-slate-200 text-left transition hover:border-emerald-500 dark:border-slate-800"
                  >
                    {thumb && (
                      <img
                        src={thumb}
                        alt={b.bull_id}
                        className="aspect-video w-full object-cover"
                      />
                    )}
                    <div className="p-2.5 text-xs">
                      <div className="flex items-center justify-between gap-1 font-semibold">
                        <span className="text-emerald-600">{b.bull_id}</span>
                        <div className="flex items-center gap-1.5">
                          {b.breed && (
                            <Badge className="border-indigo-500/30 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300">
                              {b.breed}
                              {b.breed_confidence != null
                                ? ` ${(b.breed_confidence * 100).toFixed(0)}%`
                                : ""}
                            </Badge>
                          )}
                          <span>conf {b.avg_confidence.toFixed(2)}</span>
                        </div>
                      </div>
                      <div className="mt-0.5 text-[11px] text-slate-500">
                        Seen {b.first_seen_seconds.toFixed(1)}s – {b.last_seen_seconds.toFixed(1)}s •{" "}
                        {b.unique_tamer_count} interacting tamers
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          </Card>

          <Card>
            <CardHeader
              title="Detected Bull-Holding Actions — Hump Hold (Valid)"
              subtitle="Valid Hump Holds and sustained torso holds (excluding Horn, Tail, and Leg fouls)"
              action={
                winners.length > 0 ? (
                  <Link to={`/sessions/${sessionId}/winners`}>
                    <Button variant="outline" size="sm">
                      <Award className="h-3.5 w-3.5" /> Winner Evidence
                    </Button>
                  </Link>
                ) : undefined
              }
            />
            <div className="grid gap-3 p-4 sm:grid-cols-2">
              {(() => {
                const rawHolds = holdingEvents
                  .filter(
                    (e) =>
                      !["bull_horn", "bull_tail", "bull_hind_legs"].includes(
                        e.anatomical_region || ""
                      ) &&
                      ((e.action_label === "bull_holding" && (e.duration_seconds ?? 0) > 0) ||
                        (e.anatomical_region === "bull_hump" && e.action_label !== "near_bull"))
                  )
                  .sort((a, b) => a.start_seconds - b.start_seconds);
                const grouped: Array<{
                  event_id: string;
                  bull_id: string;
                  tamer_id: string;
                  wrists: string[];
                  regions: string[];
                  start_seconds: number;
                  end_seconds: number;
                  confidence: number;
                  screenshot_path: string | null;
                  evidence_clip_path: string | null;
                }> = [];
                for (const ev of rawHolds) {
                  const evEnd = ev.end_seconds ?? ev.start_seconds;
                  const reg = ev.anatomical_region || "general_body";
                  const existing = grouped.find(
                    (g) =>
                      g.bull_id === ev.bull_id &&
                      g.tamer_id === ev.tamer_id &&
                      ev.start_seconds <= g.end_seconds + 1.8 &&
                      evEnd >= g.start_seconds - 1.8
                  );
                  if (existing) {
                    if (!existing.wrists.includes(ev.wrist)) existing.wrists.push(ev.wrist);
                    if (!existing.regions.includes(reg)) existing.regions.push(reg);
                    // Prefer Hump Hold annotated screenshot & longest clip
                    if (reg === "bull_hump" && ev.screenshot_path) {
                      existing.screenshot_path = ev.screenshot_path;
                    }
                    if (
                      ev.evidence_clip_path &&
                      (!existing.evidence_clip_path || reg === "bull_hump")
                    ) {
                      existing.evidence_clip_path = ev.evidence_clip_path;
                    }
                    existing.start_seconds = Math.min(existing.start_seconds, ev.start_seconds);
                    existing.end_seconds = Math.max(existing.end_seconds, evEnd);
                    existing.confidence = Math.max(existing.confidence, ev.confidence ?? 0);
                  } else {
                    grouped.push({
                      event_id: ev.event_id,
                      bull_id: ev.bull_id,
                      tamer_id: ev.tamer_id,
                      wrists: [ev.wrist],
                      regions: [reg],
                      start_seconds: ev.start_seconds,
                      end_seconds: evEnd,
                      confidence: ev.confidence ?? 0,
                      screenshot_path: ev.screenshot_path,
                      evidence_clip_path: ev.evidence_clip_path ?? null,
                    });
                  }
                }
                if (grouped.length === 0) {
                  return (
                    <p className="col-span-2 text-xs text-slate-500">
                      No valid Hump Hold actions detected in this session yet.
                    </p>
                  );
                }
                const winnerByBull = new Map(winners.map((w) => [w.bull_id, w]));
                const humpCount = grouped.filter((g) => g.regions.includes("bull_hump")).length;
                return (
                  <>
                    <div className="col-span-full flex flex-wrap items-center gap-2 text-xs">
                      <Badge className="border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                        Hump Hold (Valid): {humpCount}
                      </Badge>
                      <Badge className="border-slate-300 bg-slate-100 text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
                        Body Hold (Verify Hump): {grouped.length - humpCount}
                      </Badge>
                    </div>
                    {grouped.map((g) => {
                      const shot = sessionsApi.assetUrl(sessionId, g.screenshot_path);
                      const clipUrl = sessionsApi.clipUrl(sessionId, g.evidence_clip_path);
                      const isPlayingClip = Boolean(
                        clipUrl && playingClipId === `hold:${g.event_id}`
                      );
                      const dur = Math.max(0, g.end_seconds - g.start_seconds);
                      const wristLabel =
                        g.wrists.includes("left") && g.wrists.includes("right")
                          ? "Both Wrists (L+R)"
                          : g.wrists[0] === "unknown"
                            ? "Upper-Body Hump Embrace"
                            : `${g.wrists[0]} wrist`;
                      const isGoodHump = g.regions.includes("bull_hump");
                      const w = winnerByBull.get(g.bull_id);
                      return (
                        <div
                          key={g.event_id}
                          className="overflow-hidden rounded-lg border border-slate-200 text-left transition hover:border-emerald-500 dark:border-slate-800"
                        >
                          {isPlayingClip && clipUrl ? (
                            <video
                              src={clipUrl}
                              controls
                              autoPlay
                              playsInline
                              className="aspect-video w-full bg-black object-cover"
                            />
                          ) : (
                            shot && (
                              <img
                                src={shot}
                                alt={g.event_id}
                                onClick={() => setSeekTimestamp(g.start_seconds)}
                                className="aspect-video w-full cursor-pointer object-cover"
                              />
                            )
                          )}
                          <div className="space-y-1.5 p-2.5 text-xs">
                            <div className="flex items-center justify-between gap-1 font-semibold">
                              <span>
                                <span className="text-emerald-600">{g.bull_id}</span> ↔{" "}
                                <span className="text-blue-600">{g.tamer_id}</span>
                              </span>
                              {isGoodHump ? (
                                <Badge className="border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                                  VALID • Hump Hold
                                </Badge>
                              ) : (
                                <Badge className="border-blue-500/40 bg-blue-500/15 text-blue-700 dark:text-blue-300">
                                  Body Hold • {g.event_id}
                                </Badge>
                              )}
                            </div>
                            <div className="text-[11px] font-medium text-slate-700 dark:text-slate-300">
                              Hold Timing: {formatDuration(g.start_seconds)} –{" "}
                              {formatDuration(g.end_seconds)} ({dur.toFixed(2)}s)
                            </div>
                            <div className="flex flex-wrap items-center justify-between gap-1 text-[11px] text-slate-500">
                              <span>
                                {wristLabel} • conf {g.confidence.toFixed(2)}
                              </span>
                              <div className="flex items-center gap-2">
                                <button
                                  type="button"
                                  onClick={() => setSeekTimestamp(g.start_seconds)}
                                  className="font-medium text-slate-600 hover:text-emerald-600 dark:text-slate-300"
                                >
                                  Seek
                                </button>
                                {clipUrl && (
                                  <button
                                    type="button"
                                    onClick={() =>
                                      setPlayingClipId(isPlayingClip ? null : `hold:${g.event_id}`)
                                    }
                                    className="inline-flex items-center gap-1 rounded bg-emerald-600 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-emerald-700"
                                  >
                                    <Film className="h-3 w-3" />
                                    {isPlayingClip ? "Snapshot" : "Play Clip"}
                                  </button>
                                )}
                              </div>
                            </div>
                            {w && (
                              <div className="mt-1 rounded border border-slate-200 bg-slate-50 p-1.5 text-[10px] dark:border-slate-700 dark:bg-slate-800/60">
                                <div className="flex items-center justify-between font-semibold">
                                  <span>{w.judge_override_result || w.predicted_result}</span>
                                  <span>
                                    {w.provisional ? "Provisional" : w.judge_verified_status}
                                  </span>
                                </div>
                                <div className="mt-0.5 text-slate-500 dark:text-slate-400">
                                  Distance:{" "}
                                  {w.calibration_available && w.distance_travelled_meters != null
                                    ? `${w.distance_travelled_meters.toFixed(1)}m`
                                    : "Uncalibrated"}{" "}
                                  • Jumps: {w.hold_jump_count} hold / {w.observed_bull_jump_count}{" "}
                                  total
                                  {w.winning_criteria_satisfied.length > 0 &&
                                    ` • Criteria: ${w.winning_criteria_satisfied.join(", ")}`}
                                </div>
                              </div>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </>
                );
              })()}
            </div>
          </Card>
        </div>
      )}

      {/* Separate Dedicated Section: Invalid / Foul Holds Separated by Category (Horn, Tail, Leg) */}
      {(meta?.status === "completed" || foulEvents.length > 0) && (
        <Card className="border-red-200 dark:border-red-900/50">
          <CardHeader
            title={`Invalid / Foul Holds (${foulEvents.length})`}
            subtitle="Separated foul categories detected by RF-DETR: Horn Hold (Invalid), Tail Hold (Invalid), and Leg Hold (Invalid)"
            action={
              <Badge className="border-red-500/40 bg-red-500/15 text-red-700 dark:text-red-300">
                <ShieldAlert className="mr-1 h-3 w-3" /> Invalid Hold Categories
              </Badge>
            }
          />
          <div className="space-y-5 p-4">
            {(() => {
              const sortedFouls = [...foulEvents].sort(
                (a, b) => a.start_seconds - b.start_seconds
              );
              const groupedFouls: Array<{
                event_id: string;
                bull_id: string;
                tamer_id: string;
                region: string;
                start_seconds: number;
                end_seconds: number;
                confidence: number;
                safety_reason: string | null;
                screenshot_path: string | null;
                evidence_clip_path: string | null;
              }> = [];
              for (const ev of sortedFouls) {
                const evEnd = ev.end_seconds ?? ev.start_seconds;
                const reg = ev.anatomical_region || "bull_horn";
                const existing = groupedFouls.find(
                  (g) =>
                    g.bull_id === ev.bull_id &&
                    g.tamer_id === ev.tamer_id &&
                    g.region === reg &&
                    ev.start_seconds <= g.end_seconds + 1.5 &&
                    evEnd >= g.start_seconds - 1.5
                );
                if (existing) {
                  existing.start_seconds = Math.min(existing.start_seconds, ev.start_seconds);
                  existing.end_seconds = Math.max(existing.end_seconds, evEnd);
                  existing.confidence = Math.max(existing.confidence, ev.confidence ?? 0);
                  if (!existing.evidence_clip_path && ev.evidence_clip_path) {
                    existing.evidence_clip_path = ev.evidence_clip_path;
                  }
                } else {
                  groupedFouls.push({
                    event_id: ev.event_id,
                    bull_id: ev.bull_id,
                    tamer_id: ev.tamer_id,
                    region: reg,
                    start_seconds: ev.start_seconds,
                    end_seconds: evEnd,
                    confidence: ev.confidence ?? 0,
                    safety_reason: ev.safety_reason,
                    screenshot_path: ev.screenshot_path,
                    evidence_clip_path: ev.evidence_clip_path ?? null,
                  });
                }
              }

              const categories: Array<{
                region: string;
                title: string;
                badge: string;
              }> = [
                { region: "bull_horn", title: "Horn Hold (Invalid / Foul)", badge: "Horn Hold • Foul" },
                { region: "bull_tail", title: "Tail Hold (Invalid / Foul)", badge: "Tail Hold • Foul" },
                { region: "bull_hind_legs", title: "Leg Hold (Invalid / Foul)", badge: "Leg Hold • Foul" },
              ];

              return (
                <>
                  <div className="flex flex-wrap gap-2 text-xs">
                    {categories.map((cat) => {
                      const cnt = groupedFouls.filter((f) => f.region === cat.region).length;
                      return (
                        <Badge
                          key={cat.region}
                          className="border-red-500/40 bg-red-500/10 text-red-700 dark:text-red-300"
                        >
                          {cat.title}: {cnt}
                        </Badge>
                      );
                    })}
                  </div>

                  {groupedFouls.length === 0 ? (
                    <p className="text-xs text-slate-500">
                      No Horn Hold, Tail Hold, or Leg Hold fouls detected in this session.
                    </p>
                  ) : (
                    categories.map((cat) => {
                      const items = groupedFouls.filter((f) => f.region === cat.region);
                      if (items.length === 0) return null;
                      return (
                        <div key={cat.region} className="space-y-2">
                          <h4 className="text-xs font-bold uppercase tracking-wide text-red-700 dark:text-red-300">
                            {cat.title} ({items.length})
                          </h4>
                          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                            {items.map((f) => {
                              const shot = sessionsApi.assetUrl(sessionId, f.screenshot_path);
                              const clipUrl = sessionsApi.clipUrl(sessionId, f.evidence_clip_path);
                              const isPlaying = Boolean(
                                clipUrl && playingClipId === `foul:${f.event_id}`
                              );
                              const dur = Math.max(0, f.end_seconds - f.start_seconds);
                              return (
                                <div
                                  key={f.event_id}
                                  className="overflow-hidden rounded-lg border border-red-200 bg-red-50/30 text-left dark:border-red-900/50 dark:bg-red-950/15"
                                >
                                  {isPlaying && clipUrl ? (
                                    <video
                                      src={clipUrl}
                                      controls
                                      autoPlay
                                      playsInline
                                      className="aspect-video w-full bg-black object-cover"
                                    />
                                  ) : (
                                    shot && (
                                      <img
                                        src={shot}
                                        alt={`Foul ${f.event_id}`}
                                        onClick={() => setSeekTimestamp(f.start_seconds)}
                                        className="aspect-video w-full cursor-pointer object-cover"
                                      />
                                    )
                                  )}
                                  <div className="space-y-1.5 p-2.5 text-xs">
                                    <div className="flex items-center justify-between gap-1 font-semibold">
                                      <span>
                                        <span className="text-emerald-600">{f.bull_id}</span> ↔{" "}
                                        <span className="text-blue-600">{f.tamer_id}</span>
                                      </span>
                                      <Badge className="border-red-500/50 bg-red-600 text-white">
                                        {cat.badge}
                                      </Badge>
                                    </div>
                                    <div className="text-[11px] font-medium text-red-700 dark:text-red-300">
                                      Timing: {formatDuration(f.start_seconds)} –{" "}
                                      {formatDuration(f.end_seconds)} ({dur.toFixed(2)}s) • conf{" "}
                                      {f.confidence.toFixed(2)}
                                    </div>
                                    {f.safety_reason && (
                                      <div className="text-[11px] text-slate-600 dark:text-slate-400">
                                        {f.safety_reason}
                                      </div>
                                    )}
                                    <div className="flex items-center justify-between pt-0.5 text-[11px]">
                                      <button
                                        type="button"
                                        onClick={() => setSeekTimestamp(f.start_seconds)}
                                        className="font-medium text-slate-600 hover:text-red-600 dark:text-slate-300"
                                      >
                                        Jump to {formatDuration(f.start_seconds)}
                                      </button>
                                      {clipUrl && (
                                        <button
                                          type="button"
                                          onClick={() =>
                                            setPlayingClipId(
                                              isPlaying ? null : `foul:${f.event_id}`
                                            )
                                          }
                                          className="inline-flex items-center gap-1 rounded bg-red-600 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-red-700"
                                        >
                                          <Film className="h-3 w-3" />
                                          {isPlaying ? "Snapshot" : "Play Foul Clip"}
                                        </button>
                                      )}
                                    </div>
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      );
                    })
                  )}
                </>
              );
            })()}
          </div>
        </Card>
      )}

      {/* Below Video: Charts & Timelines */}
      <SessionCharts charts={charts} />
    </div>
  );
}
