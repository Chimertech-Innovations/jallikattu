import React, { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, Eye } from "lucide-react";
import { InteractionEvent, TamerRecord } from "@/types/api";
import { extractErrorMessage, sessionsApi } from "@/services/apiClient";
import { Badge, Button, Card, CardHeader, EmptyState } from "@/components/ui";
import { formatDuration, statusBadgeClass } from "@/utils/format";

export function TamerAnalyticsPage() {
  const { sessionId, tamerId } = useParams<{ sessionId: string; tamerId?: string }>();
  const [tamers, setTamers] = useState<TamerRecord[]>([]);
  const [selectedTamer, setSelectedTamer] = useState<TamerRecord | null>(null);
  const [events, setEvents] = useState<InteractionEvent[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!sessionId) return;
    setError(null);
    if (tamerId) {
      sessionsApi
        .tamerDetail(sessionId, tamerId)
        .then((res) => {
          setSelectedTamer(res.tamer);
          setEvents(res.events);
        })
        .catch((err) => setError(extractErrorMessage(err)));
    } else {
      setSelectedTamer(null);
      sessionsApi
        .tamers(sessionId)
        .then(setTamers)
        .catch((err) => setError(extractErrorMessage(err)));
    }
  }, [sessionId, tamerId]);

  if (!sessionId) return null;

  if (tamerId && selectedTamer) {
    return (
      <div className="space-y-6">
        <div className="flex items-center gap-3">
          <Link to={`/sessions/${sessionId}/tamers`}>
            <Button variant="outline" size="sm">
              <ArrowLeft className="h-4 w-4" /> All Tamers
            </Button>
          </Link>
          <h1 className="text-xl font-bold">Anonymous Tamer {selectedTamer.tamer_id}</h1>
          <Badge className={statusBadgeClass(selectedTamer.review_status)}>
            {selectedTamer.review_status}
          </Badge>
        </div>

        <Card className="grid grid-cols-2 gap-4 p-5 text-xs sm:grid-cols-4">
          <div>
            <span className="text-slate-500">First Appearance</span>
            <p className="font-semibold">{formatDuration(selectedTamer.first_seen_seconds)}</p>
          </div>
          <div>
            <span className="text-slate-500">Last Appearance</span>
            <p className="font-semibold">{formatDuration(selectedTamer.last_seen_seconds)}</p>
          </div>
          <div>
            <span className="text-slate-500">Left / Right Wrist Obs</span>
            <p className="font-semibold">
              {selectedTamer.left_wrist_observations} L / {selectedTamer.right_wrist_observations} R
            </p>
          </div>
          <div>
            <span className="text-slate-500">Total Contact Duration</span>
            <p className="font-semibold">
              {selectedTamer.total_contact_duration_seconds.toFixed(2)}s
            </p>
          </div>
        </Card>

        <Card>
          <CardHeader title={`Observed Events for ${selectedTamer.tamer_id}`} />
          <div className="overflow-x-auto p-4">
            {events.length === 0 ? (
              <EmptyState title="No events" description="No interaction events recorded for this tracked tamer." />
            ) : (
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                  <tr>
                    <th className="py-2 pr-4">Event ID</th>
                    <th className="py-2 pr-4">Bull</th>
                    <th className="py-2 pr-4">Region</th>
                    <th className="py-2 pr-4">Wrist</th>
                    <th className="py-2 pr-4">Start</th>
                    <th className="py-2 pr-4">Duration</th>
                    <th className="py-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {events.map((ev) => (
                    <tr key={ev.event_id}>
                      <td className="py-2 pr-4 font-mono">{ev.event_id}</td>
                      <td className="py-2 pr-4 font-semibold text-emerald-600">{ev.bull_id}</td>
                      <td className="py-2 pr-4">{ev.anatomical_region || ev.event_type}</td>
                      <td className="py-2 pr-4">{ev.wrist}</td>
                      <td className="py-2 pr-4">{ev.start_seconds.toFixed(1)}s</td>
                      <td className="py-2 pr-4">{(ev.duration_seconds ?? 0).toFixed(2)}s</td>
                      <td className="py-2">
                        <Badge className={statusBadgeClass(ev.review_status)}>
                          {ev.review_status}
                        </Badge>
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

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Tamer-Wise Analytics</h1>
        <p className="text-xs text-slate-500">
          Session {sessionId} — anonymous session-scoped participant tracking (spectators excluded)
        </p>
      </div>

      {error && <div className="text-sm text-red-600">{error}</div>}

      <Card>
        <div className="overflow-x-auto">
          {tamers.length === 0 ? (
            <div className="p-6">
              <EmptyState
                title="No tracked arena tamers yet"
                description="Run analysis to extract anonymous arena participant tracking statistics."
              />
            </div>
          ) : (
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-800/50 dark:text-slate-300">
                <tr>
                  <th className="px-4 py-3 font-semibold">Tamer ID</th>
                  <th className="px-4 py-3 font-semibold">Associated Bulls</th>
                  <th className="px-4 py-3 font-semibold">Interactions</th>
                  <th className="px-4 py-3 font-semibold">Left / Right Wrist</th>
                  <th className="px-4 py-3 font-semibold">Observed Duration</th>
                  <th className="px-4 py-3 font-semibold">Safety / Uncertain</th>
                  <th className="px-4 py-3 font-semibold">Status</th>
                  <th className="px-4 py-3 font-semibold">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {tamers.map((t) => (
                  <tr key={t.tamer_id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <td className="px-4 py-3 font-semibold text-blue-600 dark:text-blue-400">
                      {t.tamer_id}
                    </td>
                    <td className="px-4 py-3">
                      {t.associated_bull_ids.length > 0 ? t.associated_bull_ids.join(", ") : "—"}
                    </td>
                    <td className="px-4 py-3">{t.interaction_count}</td>
                    <td className="px-4 py-3">
                      {t.left_wrist_observations} L / {t.right_wrist_observations} R
                    </td>
                    <td className="px-4 py-3">{t.total_contact_duration_seconds.toFixed(1)}s</td>
                    <td className="px-4 py-3">
                      {t.safety_review_observations} safety • {t.uncertain_events} uncertain
                    </td>
                    <td className="px-4 py-3">
                      <Badge className={statusBadgeClass(t.review_status)}>{t.review_status}</Badge>
                    </td>
                    <td className="px-4 py-3">
                      <Link to={`/sessions/${sessionId}/tamers/${t.tamer_id}`}>
                        <Button size="sm" variant="outline">
                          <Eye className="h-3.5 w-3.5" /> View
                        </Button>
                      </Link>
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
