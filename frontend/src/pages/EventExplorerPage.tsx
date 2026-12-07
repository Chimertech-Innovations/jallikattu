import React, { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { Check, HelpCircle, PlayCircle, X } from "lucide-react";
import { EventReviewStatus, InteractionEvent } from "@/types/api";
import { extractErrorMessage, sessionsApi } from "@/services/apiClient";
import { useAppStore } from "@/stores/appStore";
import { Badge, Button, Card, EmptyState } from "@/components/ui";
import { statusBadgeClass } from "@/utils/format";

export function EventExplorerPage() {
  const { sessionId } = useParams<{ sessionId: string }>();
  const navigate = useNavigate();
  const { requestSeek } = useAppStore();

  const [events, setEvents] = useState<InteractionEvent[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [bullFilter, setBullFilter] = useState("");
  const [tamerFilter, setTamerFilter] = useState("");
  const [typeFilter, setTypeFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [minConf, setMinConf] = useState("");
  const [startTime, setStartTime] = useState("");
  const [endTime, setEndTime] = useState("");
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadEvents = async (targetPage = page) => {
    if (!sessionId) return;
    try {
      setError(null);
      const resp = await sessionsApi.events(sessionId, {
        bull_id: bullFilter || undefined,
        tamer_id: tamerFilter || undefined,
        event_type: typeFilter || undefined,
        review_status: statusFilter || undefined,
        min_confidence: minConf ? Number(minConf) : undefined,
        start_time: startTime ? Number(startTime) : undefined,
        end_time: endTime ? Number(endTime) : undefined,
        page: targetPage,
        page_size: 25,
      });
      setEvents(resp.items);
      setTotal(resp.total);
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  useEffect(() => {
    loadEvents(1);
    setPage(1);
  }, [sessionId, bullFilter, tamerFilter, typeFilter, statusFilter, minConf, startTime, endTime]);

  const handleReview = async (eventId: string, status: EventReviewStatus) => {
    if (!sessionId) return;
    try {
      const updated = await sessionsApi.reviewEvent(eventId, status, undefined, sessionId);
      setEvents((prev) => prev.map((e) => (e.event_id === eventId ? updated : e)));
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleSeekInWorkspace = (timestamp: number) => {
    if (!sessionId) return;
    requestSeek(sessionId, timestamp);
    navigate(`/sessions/${sessionId}`);
  };

  if (!sessionId) return null;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Event Explorer & Manual Review</h1>
        <p className="text-xs text-slate-500">
          Filter interaction observations, seek directly to timestamps, and confirm/reject uncertain
          contacts.
        </p>
      </div>

      {error && <div className="text-sm text-red-600">{error}</div>}

      <Card className="grid gap-3 p-4 text-xs sm:grid-cols-3 lg:grid-cols-7">
        <input
          value={bullFilter}
          onChange={(e) => setBullFilter(e.target.value)}
          placeholder="Bull ID (e.g. B-0001)"
          className="rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700"
        />
        <input
          value={tamerFilter}
          onChange={(e) => setTamerFilter(e.target.value)}
          placeholder="Tamer ID (e.g. T-0001)"
          className="rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700"
        />
        <select
          value={typeFilter}
          onChange={(e) => setTypeFilter(e.target.value)}
          className="rounded border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-900"
        >
          <option value="">All Event Types</option>
          <option value="sustained_apparent_contact">Sustained Contact</option>
          <option value="possible_anatomical_contact">Possible Anatomical Contact</option>
          <option value="general_bull_contact">General Bull Contact</option>
          <option value="person_near_bull">Person Near Bull</option>
          <option value="uncertain_interaction">Uncertain Interaction</option>
        </select>
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="rounded border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-900"
        >
          <option value="">All Review Statuses</option>
          <option value="pending">Pending</option>
          <option value="uncertain">Uncertain</option>
          <option value="confirmed">Confirmed</option>
          <option value="rejected">Rejected</option>
        </select>
        <input
          type="number"
          step="0.05"
          min="0"
          max="1"
          value={minConf}
          onChange={(e) => setMinConf(e.target.value)}
          placeholder="Min Conf (0-1)"
          className="rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700"
        />
        <input
          type="number"
          min="0"
          value={startTime}
          onChange={(e) => setStartTime(e.target.value)}
          placeholder="Start sec"
          className="rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700"
        />
        <input
          type="number"
          min="0"
          value={endTime}
          onChange={(e) => setEndTime(e.target.value)}
          placeholder="End sec"
          className="rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700"
        />
      </Card>

      <Card>
        <div className="overflow-x-auto">
          {events.length === 0 ? (
            <div className="p-6">
              <EmptyState
                title="No matching interaction events"
                description="Adjust your filters or complete video analysis to inspect timestamped interactions."
              />
            </div>
          ) : (
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-800/50 dark:text-slate-300">
                <tr>
                  <th className="px-3 py-3">Event</th>
                  <th className="px-3 py-3">Bull / Tamer</th>
                  <th className="px-3 py-3">Type & Region</th>
                  <th className="px-3 py-3">Wrist</th>
                  <th className="px-3 py-3">Time (Dur)</th>
                  <th className="px-3 py-3">Conf</th>
                  <th className="px-3 py-3">Snapshot</th>
                  <th className="px-3 py-3">Status</th>
                  <th className="px-3 py-3">Review Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {events.map((ev) => {
                  const shot = sessionsApi.assetUrl(sessionId, ev.screenshot_path);
                  return (
                    <tr key={ev.event_id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                      <td className="px-3 py-2.5 font-mono">
                        <button
                          type="button"
                          onClick={() => handleSeekInWorkspace(ev.start_seconds)}
                          className="inline-flex items-center gap-1 font-semibold text-emerald-600 hover:underline"
                          title="Seek video to this timestamp"
                        >
                          <PlayCircle className="h-3.5 w-3.5" />
                          {ev.event_id}
                        </button>
                      </td>
                      <td className="px-3 py-2.5">
                        <span className="font-semibold text-emerald-600">{ev.bull_id}</span> ↔{" "}
                        <span className="font-semibold text-blue-600">{ev.tamer_id}</span>
                      </td>
                      <td className="px-3 py-2.5">
                        <div>{ev.anatomical_region || "—"}</div>
                        <div className="text-[11px] text-slate-500">{ev.event_type}</div>
                        {ev.action_label === "bull_holding" && (
                          <Badge className="mt-0.5 mr-1 border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300">
                            Holding Action
                          </Badge>
                        )}
                        {ev.safety_review_flag && (
                          <Badge className="mt-0.5 border-red-500/30 bg-red-500/15 text-red-600">
                            Safety Review
                          </Badge>
                        )}
                      </td>
                      <td className="px-3 py-2.5 capitalize">{ev.wrist}</td>
                      <td className="px-3 py-2.5 font-mono">
                        {ev.start_seconds.toFixed(1)}s ({(ev.duration_seconds ?? 0).toFixed(1)}s)
                      </td>
                      <td className="px-3 py-2.5">
                        {ev.confidence != null ? ev.confidence.toFixed(2) : "—"}
                      </td>
                      <td className="px-3 py-2.5">
                        {shot ? (
                          <img
                            src={shot}
                            alt={ev.event_id}
                            onClick={() => setPreviewUrl(shot)}
                            className="h-10 w-14 cursor-pointer rounded object-cover"
                          />
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="px-3 py-2.5">
                        <Badge className={statusBadgeClass(ev.review_status)}>
                          {ev.review_status}
                        </Badge>
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            onClick={() => handleReview(ev.event_id, "confirmed")}
                            title="Confirm"
                            className="rounded border border-emerald-300 p-1 text-emerald-600 hover:bg-emerald-50"
                          >
                            <Check className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => handleReview(ev.event_id, "uncertain")}
                            title="Mark Uncertain"
                            className="rounded border border-amber-300 p-1 text-amber-600 hover:bg-amber-50"
                          >
                            <HelpCircle className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => handleReview(ev.event_id, "rejected")}
                            title="Reject"
                            className="rounded border border-red-300 p-1 text-red-600 hover:bg-red-50"
                          >
                            <X className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>

        <div className="flex items-center justify-between border-t border-slate-100 px-4 py-3 text-xs dark:border-slate-800">
          <span>Showing {events.length} of {total} events</span>
          <div className="flex gap-2">
            <Button
              size="sm"
              variant="outline"
              disabled={page <= 1}
              onClick={() => {
                const next = page - 1;
                setPage(next);
                loadEvents(next);
              }}
            >
              Previous
            </Button>
            <Button
              size="sm"
              variant="outline"
              disabled={page * 25 >= total}
              onClick={() => {
                const next = page + 1;
                setPage(next);
                loadEvents(next);
              }}
            >
              Next
            </Button>
          </div>
        </div>
      </Card>

      {previewUrl && (
        <div
          onClick={() => setPreviewUrl(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
        >
          <img src={previewUrl} alt="Event snapshot" className="max-h-[85vh] rounded-xl shadow-2xl" />
        </div>
      )}
    </div>
  );
}
