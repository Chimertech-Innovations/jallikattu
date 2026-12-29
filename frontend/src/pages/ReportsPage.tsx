import React, { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Award, Download, Printer } from "lucide-react";
import {
  BullRecord,
  InteractionEvent,
  SessionDetailResponse,
  TamerRecord,
  WinnerAnalysisResult,
} from "@/types/api";
import { extractErrorMessage, sessionsApi } from "@/services/apiClient";
import { Badge, Button, Card, CardHeader, StatCard } from "@/components/ui";
import { formatDuration, statusBadgeClass } from "@/utils/format";

export function ReportsPage() {
  const { sessionId } = useParams<{ sessionId: string }>();
  const [detail, setDetail] = useState<SessionDetailResponse | null>(null);
  const [bulls, setBulls] = useState<BullRecord[]>([]);
  const [tamers, setTamers] = useState<TamerRecord[]>([]);
  const [events, setEvents] = useState<InteractionEvent[]>([]);
  const [winners, setWinners] = useState<WinnerAnalysisResult[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!sessionId) return;
    Promise.all([
      sessionsApi.get(sessionId),
      sessionsApi.bulls(sessionId),
      sessionsApi.tamers(sessionId),
      sessionsApi.events(sessionId, { page: 1, page_size: 500 }),
      sessionsApi.winners(sessionId).catch(() => []),
    ])
      .then(([d, b, t, e, w]) => {
        setDetail(d);
        setBulls(b);
        setTamers(t);
        setEvents(e.items);
        setWinners(w);
      })
      .catch((err) => setError(extractErrorMessage(err)));
  }, [sessionId]);

  if (!sessionId) return null;

  const summary = detail?.metadata.summary;
  const safetyEvents = events.filter((e) => e.safety_review_flag);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">Analytical Reports — {sessionId}</h1>
          <p className="text-xs text-slate-500">
            {detail?.metadata.video_name} • {formatDuration(detail?.metadata.duration_seconds)}
          </p>
        </div>

        <div className="no-print flex flex-wrap gap-2">
          <a href={sessionsApi.exportThresholdCsvUrl(sessionId)} download>
            <Button size="sm">
              <Download className="h-3.5 w-3.5" /> Analysis CSV (Fouls &amp; Thresholds)
            </Button>
          </a>
          <a href={sessionsApi.exportCsvUrl(sessionId)} download>
            <Button variant="outline" size="sm">
              <Download className="h-3.5 w-3.5" /> Full Summary CSV
            </Button>
          </a>
          <a href={sessionsApi.exportXlsxUrl(sessionId)} download>
            <Button variant="outline" size="sm">
              <Download className="h-3.5 w-3.5" /> Excel (.xlsx)
            </Button>
          </a>
          <a href={sessionsApi.exportJsonUrl(sessionId)} download>
            <Button variant="outline" size="sm">
              <Download className="h-3.5 w-3.5" /> JSON
            </Button>
          </a>
          <Button size="sm" onClick={() => window.print()}>
            <Printer className="h-3.5 w-3.5" /> Print Report
          </Button>
        </div>
      </div>

      {error && <div className="text-sm text-red-600">{error}</div>}

      {summary && (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <StatCard label="Unique Tracked Bulls" value={summary.unique_bulls} accent="emerald" />
          <StatCard label="Unique Arena Tamers" value={summary.unique_tamers} accent="blue" />
          <StatCard
            label="Bull Entries / Exits"
            value={`${summary.bull_entry_count} / ${summary.bull_exit_count}`}
          />
          <StatCard
            label="Safety Review Flags"
            value={summary.safety_review_flags}
            accent="red"
          />
        </div>
      )}

      <Card>
        <CardHeader
          title="Provisional Jallikattu Winner Analysis"
          subtitle={`${winners.length} bull evaluation(s) — provisional until verified by an authorised judge`}
          action={
            <Link to={`/sessions/${sessionId}/winners`} className="no-print">
              <Button variant="outline" size="sm">
                <Award className="h-3.5 w-3.5" /> Evidence &amp; Judge Review
              </Button>
            </Link>
          }
        />
        <div className="overflow-x-auto p-4">
          {winners.length === 0 ? (
            <p className="text-xs text-slate-500">No winner evaluations recorded for this session yet.</p>
          ) : (
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                <tr>
                  <th className="py-2 pr-4">Bull ID</th>
                  <th className="py-2 pr-4">Tamer ID</th>
                  <th className="py-2 pr-4">Hold Dur</th>
                  <th className="py-2 pr-4">Distance</th>
                  <th className="py-2 pr-4">Jumps</th>
                  <th className="py-2 pr-4">Predicted Result</th>
                  <th className="py-2 pr-4">Confidence</th>
                  <th className="py-2">Judge Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {winners.map((w) => (
                  <tr key={w.bull_id}>
                    <td className="py-2 pr-4 font-semibold">{w.bull_id}</td>
                    <td className="py-2 pr-4">{w.associated_tamer_id || "—"}</td>
                    <td className="py-2 pr-4">{w.observed_holding_duration_seconds.toFixed(1)}s</td>
                    <td className="py-2 pr-4">
                      {w.distance_travelled_meters != null
                        ? `${w.distance_travelled_meters.toFixed(1)}m`
                        : "Uncalibrated"}
                    </td>
                    <td className="py-2 pr-4">{w.observed_bull_jump_count}</td>
                    <td className="py-2 pr-4 font-medium">
                      {w.judge_override_result || w.predicted_result}
                    </td>
                    <td className="py-2 pr-4">{(w.ai_confidence * 100).toFixed(0)}%</td>
                    <td className="py-2">
                      <Badge>
                        {w.provisional
                          ? `Provisional (${w.judge_verified_status})`
                          : w.judge_verified_status}
                      </Badge>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </Card>

      <Card>
        <CardHeader title="Bull-Wise Summary Report" subtitle={`${bulls.length} tracked bull(s)`} />
        <div className="overflow-x-auto p-4">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
              <tr>
                <th className="py-2 pr-4">Bull ID</th>
                <th className="py-2 pr-4">Entry</th>
                <th className="py-2 pr-4">Exit</th>
                <th className="py-2 pr-4">Tamers</th>
                <th className="py-2 pr-4">Events</th>
                <th className="py-2 pr-4">Hump/Horn/Tail/Legs</th>
                <th className="py-2">Total Dur</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {bulls.map((b) => (
                <tr key={b.bull_id}>
                  <td className="py-2 pr-4 font-semibold">{b.bull_id}</td>
                  <td className="py-2 pr-4">{formatDuration(b.entry_timestamp ?? b.first_seen_seconds)}</td>
                  <td className="py-2 pr-4">{formatDuration(b.exit_timestamp ?? b.last_seen_seconds)}</td>
                  <td className="py-2 pr-4">{b.unique_tamer_count}</td>
                  <td className="py-2 pr-4">{b.interaction_count}</td>
                  <td className="py-2 pr-4">
                    {b.hump_contacts}/{b.horn_contacts}/{b.tail_contacts}/{b.hind_leg_contacts}
                  </td>
                  <td className="py-2">{b.total_interaction_duration_seconds.toFixed(1)}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card>
        <CardHeader title="Tamer-Wise Summary Report" subtitle={`${tamers.length} tracked tamer(s)`} />
        <div className="overflow-x-auto p-4">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
              <tr>
                <th className="py-2 pr-4">Tamer ID</th>
                <th className="py-2 pr-4">Associated Bulls</th>
                <th className="py-2 pr-4">Events</th>
                <th className="py-2 pr-4">L / R Wrist</th>
                <th className="py-2">Contact Duration</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {tamers.map((t) => (
                <tr key={t.tamer_id}>
                  <td className="py-2 pr-4 font-semibold">{t.tamer_id}</td>
                  <td className="py-2 pr-4">{t.associated_bull_ids.join(", ") || "—"}</td>
                  <td className="py-2 pr-4">{t.interaction_count}</td>
                  <td className="py-2 pr-4">
                    {t.left_wrist_observations} / {t.right_wrist_observations}
                  </td>
                  <td className="py-2">{t.total_contact_duration_seconds.toFixed(1)}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card>
        <CardHeader
          title="Safety Observation Report"
          subtitle={`${safetyEvents.length} flagged safety review observation(s)`}
        />
        <div className="overflow-x-auto p-4">
          {safetyEvents.length === 0 ? (
            <p className="text-xs text-slate-500">No safety review observations flagged in this session.</p>
          ) : (
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                <tr>
                  <th className="py-2 pr-4">Event ID</th>
                  <th className="py-2 pr-4">Pair</th>
                  <th className="py-2 pr-4">Time</th>
                  <th className="py-2 pr-4">Reason</th>
                  <th className="py-2">Review</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {safetyEvents.map((ev) => (
                  <tr key={ev.event_id}>
                    <td className="py-2 pr-4 font-mono">{ev.event_id}</td>
                    <td className="py-2 pr-4">
                      {ev.bull_id} ↔ {ev.tamer_id}
                    </td>
                    <td className="py-2 pr-4">{ev.start_seconds.toFixed(1)}s</td>
                    <td className="py-2 pr-4 text-red-600 dark:text-red-400">
                      {ev.safety_reason || ev.anatomical_region}
                    </td>
                    <td className="py-2">
                      <Badge className={statusBadgeClass(ev.review_status)}>{ev.review_status}</Badge>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </Card>
    </div>
  );
}
