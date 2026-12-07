import React, { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import {
  AlertTriangle,
  Award,
  CheckCircle2,
  Gavel,
  PlayCircle,
  ShieldAlert,
} from "lucide-react";
import {
  PredictedWinnerResult,
  WinnerAnalysisResult,
  InteractionEvent,
} from "@/types/api";
import { extractErrorMessage, sessionsApi } from "@/services/apiClient";
import { useAppStore } from "@/stores/appStore";
import { Badge, Button, Card, CardHeader, EmptyState } from "@/components/ui";
import { formatDuration } from "@/utils/format";

function resultBadgeStyle(res: PredictedWinnerResult): string {
  switch (res) {
    case "Tamer Likely Won":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300";
    case "Bull Likely Won":
      return "border-blue-500/40 bg-blue-500/15 text-blue-700 dark:text-blue-300";
    case "Tamer Disqualified":
      return "border-red-500/40 bg-red-500/15 text-red-700 dark:text-red-300";
    case "Manual Review Required":
    default:
      return "border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300";
  }
}

export function WinnerAnalysisPage() {
  const { sessionId } = useParams<{ sessionId: string }>();
  const navigate = useNavigate();
  const { requestSeek } = useAppStore();

  const [winners, setWinners] = useState<WinnerAnalysisResult[]>([]);
  const [foulEvents, setFoulEvents] = useState<InteractionEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [overrideSelection, setOverrideSelection] = useState<Record<string, PredictedWinnerResult>>({});
  const [judgeNotes, setJudgeNotes] = useState<Record<string, string>>({});
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const loadWinners = async () => {
    if (!sessionId) return;
    try {
      setError(null);
      const [data, foulResp] = await Promise.all([
        sessionsApi.winners(sessionId),
        sessionsApi.events(sessionId, { foul_only: true, page: 1, page_size: 2000 }).catch(() => ({
          items: [],
          total: 0,
          page: 1,
          page_size: 50,
          total_pages: 1,
        })),
      ]);
      setWinners(data);
      setFoulEvents(foulResp.items);
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadWinners();
  }, [sessionId]);

  if (!sessionId) return null;

  const handleJudgeAction = async (
    bullId: string,
    status: "approved" | "overridden",
    currentPred: PredictedWinnerResult
  ) => {
    try {
      const overrideVal =
        status === "overridden" ? overrideSelection[bullId] || currentPred : null;
      const updated = await sessionsApi.verifyWinner(sessionId, bullId, {
        judge_verified_status: status,
        judge_override_result: overrideVal,
        judge_note: judgeNotes[bullId] || undefined,
      });
      setWinners((prev) => prev.map((w) => (w.bull_id === bullId ? updated : w)));
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleSeekWorkspace = (ts: number) => {
    requestSeek(sessionId, ts);
    navigate(`/sessions/${sessionId}`);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">
            Jallikattu Winner Analysis — {sessionId}
          </h1>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Provisional rule evaluation per detected bull (15m hold, 30s hold, 3 bull jumps, and
            foul/disqualification checks).
          </p>
        </div>
      </div>

      <div className="flex items-start gap-3 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-900 dark:border-amber-800/60 dark:bg-amber-950/30 dark:text-amber-200">
        <Gavel className="mt-0.5 h-4 w-4 shrink-0" />
        <div>
          <strong>Provisional AI Prediction Notice:</strong> All AI-predicted results remain{" "}
          <strong>provisional</strong> until reviewed and verified by an authorised Jallikattu
          judge. Wrist proximity alone is never treated as a confirmed hump hold.
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-700">
          {error}
        </div>
      )}

      {loading ? (
        <p className="text-sm text-slate-500">Evaluating winner rules...</p>
      ) : winners.length === 0 ? (
        <EmptyState
          title="No bull winner evaluations yet"
          description="Complete video analysis for this session to compute per-bull holding duration, jumps, distance, violations, and provisional winner predictions."
        />
      ) : (
        <div className="space-y-6">
          {winners.map((w) => {
            const clipUrl = sessionsApi.clipUrl(sessionId, w.evidence_clip_path);
            const effectiveResult =
              w.judge_verified_status === "overridden" && w.judge_override_result
                ? w.judge_override_result
                : w.predicted_result;

            return (
              <Card key={w.bull_id}>
                <CardHeader
                  title={`Bull ${w.bull_id}${w.bull_breed ? ` (${w.bull_breed})` : ""} ${
                    w.associated_tamer_id ? `↔ Tamer ${w.associated_tamer_id}` : "(No holding tamer)"
                  }`}
                  subtitle={`Evidence window: ${formatDuration(
                    w.evidence_start_seconds
                  )} – ${formatDuration(w.evidence_end_seconds)} • AI Confidence: ${(
                    w.ai_confidence * 100
                  ).toFixed(1)}%${
                    w.bull_breed && w.bull_breed_confidence != null
                      ? ` • Breed Confidence: ${(w.bull_breed_confidence * 100).toFixed(0)}%`
                      : ""
                  }`}
                  action={
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge className={resultBadgeStyle(effectiveResult)}>
                        <Award className="mr-1 h-3.5 w-3.5" />
                        {effectiveResult}
                      </Badge>
                      <Badge
                        className={
                          w.judge_verified_status === "unverified"
                            ? "border-slate-300 bg-slate-100 text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
                            : "border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        }
                      >
                        {w.judge_verified_status === "unverified"
                          ? "Provisional (Unverified)"
                          : `Judge ${w.judge_verified_status}`}
                      </Badge>
                    </div>
                  }
                />

                <div className="grid gap-6 p-5 lg:grid-cols-12">
                  {/* Left: Metrics, Rules & Judge Controls */}
                  <div className="space-y-4 text-xs lg:col-span-7">
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                      <div className="rounded-lg border border-slate-200 p-2.5 dark:border-slate-800">
                        <div className="text-slate-500">Holding Duration</div>
                        <div className="mt-0.5 text-base font-bold">
                          {w.observed_holding_duration_seconds.toFixed(2)}s
                        </div>
                      </div>
                      <div className="rounded-lg border border-slate-200 p-2.5 dark:border-slate-800">
                        <div className="text-slate-500">Distance Travelled</div>
                        <div className="mt-0.5 text-base font-bold">
                          {w.calibration_available && w.distance_travelled_meters != null
                            ? `${w.distance_travelled_meters.toFixed(2)} m`
                            : "Uncalibrated"}
                        </div>
                        <div className="text-[10px] text-slate-400">
                          {w.distance_travelled_pixels.toFixed(0)} px
                        </div>
                      </div>
                      <div className="rounded-lg border border-slate-200 p-2.5 dark:border-slate-800">
                        <div className="text-slate-500">Bull Jump Count</div>
                        <div className="mt-0.5 text-base font-bold">
                          {w.observed_bull_jump_count} total
                        </div>
                        <div className="text-[10px] text-slate-400">
                          {w.hold_jump_count} during hold
                        </div>
                      </div>
                      <div className="rounded-lg border border-slate-200 p-2.5 dark:border-slate-800">
                        <div className="text-slate-500">AI Confidence</div>
                        <div className="mt-0.5 text-base font-bold">
                          {(w.ai_confidence * 100).toFixed(0)}%
                        </div>
                      </div>
                    </div>

                    <div className="grid gap-3 sm:grid-cols-2">
                      <div className="rounded-lg border border-slate-200 p-3 dark:border-slate-800">
                        <div className="font-semibold text-emerald-700 dark:text-emerald-400">
                          Winning Criteria Satisfied
                        </div>
                        {w.winning_criteria_satisfied.length === 0 ? (
                          <p className="mt-1 text-slate-500">None verified</p>
                        ) : (
                          <ul className="mt-1 list-disc pl-4 space-y-0.5">
                            {w.winning_criteria_satisfied.map((c) => (
                              <li key={c}>{c}</li>
                            ))}
                          </ul>
                        )}
                      </div>

                      <div className="rounded-lg border border-slate-200 p-3 dark:border-slate-800">
                        <div className="font-semibold text-red-700 dark:text-red-400">
                          Detected Rule Violations
                        </div>
                        {w.rule_violations.length === 0 ? (
                          <p className="mt-1 text-slate-500">No violations detected</p>
                        ) : (
                          <ul className="mt-1 list-disc pl-4 space-y-0.5 text-red-600 dark:text-red-400">
                            {w.rule_violations.map((v) => (
                              <li key={v}>
                                <ShieldAlert className="mr-1 inline h-3 w-3" />
                                {v}
                              </li>
                            ))}
                          </ul>
                        )}
                      </div>
                    </div>

                    {w.uncertainty_reasons.length > 0 && (
                      <div className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-amber-900 dark:border-amber-800/50 dark:bg-amber-950/30 dark:text-amber-200">
                        <div className="flex items-center gap-1.5 font-semibold">
                          <AlertTriangle className="h-3.5 w-3.5" /> Uncertainty / Review Reasons
                        </div>
                        <ul className="mt-1 list-disc pl-4 space-y-0.5">
                          {w.uncertainty_reasons.map((r, i) => (
                            <li key={i}>{r}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {/* Per-Tamer Attempt Breakdown */}
                    {w.attempt_evaluations.length > 0 && (
                      <div>
                        <div className="mb-1.5 font-semibold text-slate-700 dark:text-slate-300">
                          Tamer Attempts Evaluated ({w.attempt_evaluations.length})
                        </div>
                        <div className="overflow-x-auto rounded-lg border border-slate-200 dark:border-slate-800">
                          <table className="w-full text-left text-[11px]">
                            <thead className="bg-slate-50 text-slate-500 dark:bg-slate-800/50">
                              <tr>
                                <th className="px-2.5 py-2">Tamer</th>
                                <th className="px-2.5 py-2">Span</th>
                                <th className="px-2.5 py-2">Dur</th>
                                <th className="px-2.5 py-2">Hump Verified</th>
                                <th className="px-2.5 py-2">Jumps</th>
                                <th className="px-2.5 py-2">Status</th>
                              </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                              {w.attempt_evaluations.map((att) => (
                                <tr key={att.tamer_id}>
                                  <td className="px-2.5 py-1.5 font-semibold text-blue-600">
                                    {att.tamer_id}
                                  </td>
                                  <td className="px-2.5 py-1.5 font-mono">
                                    {att.hold_start_seconds.toFixed(1)}s–{att.hold_end_seconds.toFixed(1)}s
                                  </td>
                                  <td className="px-2.5 py-1.5">{att.holding_duration_seconds.toFixed(2)}s</td>
                                  <td className="px-2.5 py-1.5">
                                    {att.hump_hold_verified ? "Yes" : "No"}
                                  </td>
                                  <td className="px-2.5 py-1.5">{att.jumps_during_hold}</td>
                                  <td className="px-2.5 py-1.5 capitalize">{att.attempt_status}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    {/* Authorised Judge Verification Panel */}
                    <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-800/40">
                      <div className="mb-2 font-semibold">Authorised Judge Verification</div>
                      <div className="flex flex-wrap items-center gap-2">
                        <input
                          type="text"
                          value={judgeNotes[w.bull_id] ?? w.judge_note ?? ""}
                          onChange={(e) =>
                            setJudgeNotes((prev) => ({ ...prev, [w.bull_id]: e.target.value }))
                          }
                          placeholder="Judge remark / ruling note..."
                          className="min-w-[180px] flex-1 rounded border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-900"
                        />
                        <Button
                          size="sm"
                          onClick={() =>
                            handleJudgeAction(w.bull_id, "approved", w.predicted_result)
                          }
                        >
                          <CheckCircle2 className="h-3.5 w-3.5" /> Approve AI Result
                        </Button>
                        <select
                          value={overrideSelection[w.bull_id] || w.predicted_result}
                          onChange={(e) =>
                            setOverrideSelection((prev) => ({
                              ...prev,
                              [w.bull_id]: e.target.value as PredictedWinnerResult,
                            }))
                          }
                          className="rounded border border-slate-300 bg-white px-2 py-1.5 dark:border-slate-700 dark:bg-slate-900"
                        >
                          <option value="Tamer Likely Won">Tamer Likely Won</option>
                          <option value="Bull Likely Won">Bull Likely Won</option>
                          <option value="Tamer Disqualified">Tamer Disqualified</option>
                          <option value="Manual Review Required">Manual Review Required</option>
                        </select>
                        <Button
                          size="sm"
                          variant="outline"
                          onClick={() =>
                            handleJudgeAction(w.bull_id, "overridden", w.predicted_result)
                          }
                        >
                          Override
                        </Button>
                      </div>
                    </div>
                  </div>

                  {/* Right: Playable Evidence Clip & Screenshots */}
                  <div className="space-y-3 lg:col-span-5">
                    <div className="flex items-center justify-between text-xs font-semibold">
                      <span>Playable Evidence Clip</span>
                      <button
                        type="button"
                        onClick={() => handleSeekWorkspace(w.evidence_start_seconds)}
                        className="inline-flex items-center gap-1 text-emerald-600 hover:underline"
                      >
                        <PlayCircle className="h-3.5 w-3.5" /> Open in Workspace
                      </button>
                    </div>
                    {clipUrl ? (
                      <video
                        src={clipUrl}
                        controls
                        className="aspect-video w-full rounded-lg border border-slate-200 bg-black dark:border-slate-700"
                      />
                    ) : (
                      <div className="flex aspect-video items-center justify-center rounded-lg border border-dashed border-slate-300 text-xs text-slate-400 dark:border-slate-700">
                        Evidence clip unavailable (click Open in Workspace to seek)
                      </div>
                    )}

                    {w.evidence_screenshots.length > 0 && (
                      <div>
                        <div className="mb-1.5 text-xs font-semibold">Supporting Screenshots</div>
                        <div className="grid grid-cols-2 gap-2">
                          {w.evidence_screenshots.map((sp, idx) => {
                            const url = sessionsApi.assetUrl(sessionId, sp);
                            return url ? (
                              <img
                                key={idx}
                                src={url}
                                alt={`Evidence ${w.bull_id}-${idx + 1}`}
                                onClick={() => setPreviewUrl(url)}
                                className="aspect-video w-full cursor-pointer rounded-md border border-slate-200 object-cover hover:border-emerald-500 dark:border-slate-700"
                              />
                            ) : null;
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              </Card>
            );
          })}
        </div>
      )}

      {foulEvents.length > 0 && (
        <Card className="border-red-200 dark:border-red-900/50">
          <CardHeader
            title={`Detected Foul Actions (${foulEvents.length})`}
            subtitle="Separated horn, tail, and hind-leg violation evidence (RF-DETR)"
          />
          <div className="grid gap-4 p-4 sm:grid-cols-2 lg:grid-cols-3">
            {foulEvents.map((f) => {
              const clipUrl = sessionsApi.clipUrl(sessionId, f.evidence_clip_path ?? null);
              const shotUrl = sessionsApi.assetUrl(sessionId, f.screenshot_path);
              const badgeTxt =
                f.anatomical_region === "bull_horn"
                  ? "Horn Hold • Foul"
                  : f.anatomical_region === "bull_tail"
                    ? "Tail Hold • Foul"
                    : f.anatomical_region === "bull_hind_legs"
                      ? "Leg Hold • Foul"
                      : "Foul";
              return (
                <div
                  key={f.event_id}
                  className="overflow-hidden rounded-lg border border-red-200 bg-red-50/30 p-2.5 text-xs dark:border-red-900/50 dark:bg-red-950/15"
                >
                  {clipUrl ? (
                    <video
                      src={clipUrl}
                      controls
                      className="mb-2 aspect-video w-full rounded bg-black object-cover"
                    />
                  ) : (
                    shotUrl && (
                      <img
                        src={shotUrl}
                        alt={f.event_id}
                        onClick={() => setPreviewUrl(shotUrl)}
                        className="mb-2 aspect-video w-full cursor-pointer rounded object-cover"
                      />
                    )
                  )}
                  <div className="flex items-center justify-between font-semibold">
                    <span>
                      <span className="text-emerald-600">{f.bull_id}</span> ↔{" "}
                      <span className="text-blue-600">{f.tamer_id}</span>
                    </span>
                    <Badge className="border-red-500/50 bg-red-600 text-white">{badgeTxt}</Badge>
                  </div>
                  <div className="mt-1 text-[11px] text-red-700 dark:text-red-300">
                    {formatDuration(f.start_seconds)} –{" "}
                    {formatDuration(f.end_seconds ?? f.start_seconds)} (
                    {(f.duration_seconds ?? 0).toFixed(2)}s)
                  </div>
                  {f.safety_reason && (
                    <div className="mt-0.5 text-[11px] text-slate-600 dark:text-slate-400">
                      {f.safety_reason}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </Card>
      )}

      {previewUrl && (
        <div
          onClick={() => setPreviewUrl(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
        >
          <img src={previewUrl} alt="Evidence snapshot" className="max-h-[85vh] rounded-xl shadow-2xl" />
        </div>
      )}
    </div>
  );
}
