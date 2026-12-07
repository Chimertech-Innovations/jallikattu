import React, { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  getFilteredRowModel,
  getSortedRowModel,
  SortingState,
  useReactTable,
} from "@tanstack/react-table";
import { ArrowLeft, ArrowUpDown, Eye, Search } from "lucide-react";
import { BullRecord, InteractionEvent } from "@/types/api";
import { extractErrorMessage, sessionsApi } from "@/services/apiClient";
import { Badge, Button, Card, CardHeader, EmptyState } from "@/components/ui";
import { formatDuration, statusBadgeClass } from "@/utils/format";

const colHelper = createColumnHelper<BullRecord>();

export function BullAnalyticsPage() {
  const { sessionId, bullId } = useParams<{ sessionId: string; bullId?: string }>();
  const [bulls, setBulls] = useState<BullRecord[]>([]);
  const [selectedBull, setSelectedBull] = useState<BullRecord | null>(null);
  const [bullEvents, setBullEvents] = useState<InteractionEvent[]>([]);
  const [globalFilter, setGlobalFilter] = useState("");
  const [sorting, setSorting] = useState<SortingState>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!sessionId) return;
    setError(null);
    if (bullId) {
      sessionsApi
        .bullDetail(sessionId, bullId)
        .then((res) => {
          setSelectedBull(res.bull);
          setBullEvents(res.events);
        })
        .catch((err) => setError(extractErrorMessage(err)));
    } else {
      setSelectedBull(null);
      sessionsApi
        .bulls(sessionId)
        .then(setBulls)
        .catch((err) => setError(extractErrorMessage(err)));
    }
  }, [sessionId, bullId]);

  const columns = useMemo(
    () => [
      colHelper.accessor("bull_id", {
        header: "Bull ID",
        cell: (info) => <span className="font-semibold text-emerald-700 dark:text-emerald-400">{info.getValue()}</span>,
      }),
      colHelper.display({
        id: "breed",
        header: "Breed (DINOv2)",
        cell: (info) => {
          const b = info.row.original;
          return b.breed ? (
            <Badge className="border-indigo-500/30 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300">
              {b.breed}
              {b.breed_confidence != null ? ` (${(b.breed_confidence * 100).toFixed(0)}%)` : ""}
            </Badge>
          ) : (
            <span className="text-xs text-slate-400">—</span>
          );
        },
      }),
      colHelper.display({
        id: "thumbnail",
        header: "Thumbnail",
        cell: (info) => {
          const thumb = sessionsApi.assetUrl(sessionId!, info.row.original.thumbnail_path);
          return thumb ? (
            <img src={thumb} alt={info.row.original.bull_id} className="h-10 w-14 rounded object-cover" />
          ) : (
            <span className="text-xs text-slate-400">N/A</span>
          );
        },
      }),
      colHelper.accessor("entry_timestamp", {
        header: "Entry Time",
        cell: (info) => formatDuration(info.getValue() ?? info.row.original.first_seen_seconds),
      }),
      colHelper.accessor("exit_timestamp", {
        header: "Exit Time",
        cell: (info) => formatDuration(info.getValue() ?? info.row.original.last_seen_seconds),
      }),
      colHelper.accessor("unique_tamer_count", { header: "Unique Tamers" }),
      colHelper.accessor("interaction_count", { header: "Interactions" }),
      colHelper.accessor("total_interaction_duration_seconds", {
        header: "Contact Duration",
        cell: (info) => `${info.getValue().toFixed(1)}s`,
      }),
      colHelper.accessor("review_flags", {
        header: "Review Flags",
        cell: (info) =>
          info.getValue() > 0 ? (
            <Badge className="border-red-500/30 bg-red-500/15 text-red-700 dark:text-red-300">
              {info.getValue()} flag(s)
            </Badge>
          ) : (
            <span className="text-xs text-slate-400">0</span>
          ),
      }),
      colHelper.display({
        id: "actions",
        header: "Details",
        cell: (info) => (
          <Link to={`/sessions/${sessionId}/bulls/${info.row.original.bull_id}`}>
            <Button size="sm" variant="outline">
              <Eye className="h-3.5 w-3.5" /> View
            </Button>
          </Link>
        ),
      }),
    ],
    [sessionId]
  );

  const table = useReactTable({
    data: bulls,
    columns,
    state: { globalFilter, sorting },
    onGlobalFilterChange: setGlobalFilter,
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getFilteredRowModel: getFilteredRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });

  if (!sessionId) return null;

  if (bullId && selectedBull) {
    const thumb = sessionsApi.assetUrl(sessionId, selectedBull.thumbnail_path);
    return (
      <div className="space-y-6">
        <div className="flex items-center gap-3">
          <Link to={`/sessions/${sessionId}/bulls`}>
            <Button variant="outline" size="sm">
              <ArrowLeft className="h-4 w-4" /> All Bulls
            </Button>
          </Link>
          <h1 className="text-xl font-bold">Bull {selectedBull.bull_id} Analytics</h1>
          {selectedBull.breed && (
            <Badge className="border-indigo-500/30 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300">
              Breed: {selectedBull.breed}
              {selectedBull.breed_confidence != null
                ? ` (${(selectedBull.breed_confidence * 100).toFixed(1)}%)`
                : ""}
            </Badge>
          )}
          <Badge className={statusBadgeClass(selectedBull.review_status)}>
            {selectedBull.review_status}
          </Badge>
        </div>

        <Card className="p-5">
          <div className="grid gap-5 md:grid-cols-4">
            {thumb && (
              <img src={thumb} alt={selectedBull.bull_id} className="aspect-video w-full rounded-lg object-cover" />
            )}
            <div className="grid grid-cols-2 gap-3 text-xs md:col-span-3 sm:grid-cols-4">
              <div><span className="text-slate-500">First Seen</span><p className="font-semibold">{formatDuration(selectedBull.first_seen_seconds)}</p></div>
              <div><span className="text-slate-500">Last Seen</span><p className="font-semibold">{formatDuration(selectedBull.last_seen_seconds)}</p></div>
              <div><span className="text-slate-500">Entry Crossing</span><p className="font-semibold">{formatDuration(selectedBull.entry_timestamp)}</p></div>
              <div><span className="text-slate-500">Exit Crossing</span><p className="font-semibold">{formatDuration(selectedBull.exit_timestamp)}</p></div>
              <div><span className="text-slate-500">Hump Contacts</span><p className="font-semibold text-emerald-600">{selectedBull.hump_contacts}</p></div>
              <div><span className="text-slate-500">Horn Contacts</span><p className="font-semibold text-red-600">{selectedBull.horn_contacts}</p></div>
              <div><span className="text-slate-500">Tail Contacts</span><p className="font-semibold text-amber-600">{selectedBull.tail_contacts}</p></div>
              <div><span className="text-slate-500">Hind-Leg Contacts</span><p className="font-semibold">{selectedBull.hind_leg_contacts}</p></div>
            </div>
          </div>
        </Card>

        <Card>
          <CardHeader title={`Interaction Timeline for ${selectedBull.bull_id}`} subtitle={`${bullEvents.length} observed events`} />
          <div className="overflow-x-auto p-4">
            {bullEvents.length === 0 ? (
              <EmptyState title="No interactions recorded" description="No wrist-to-bull interaction events were observed for this bull." />
            ) : (
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                  <tr>
                    <th className="py-2 pr-4">Event ID</th>
                    <th className="py-2 pr-4">Tamer</th>
                    <th className="py-2 pr-4">Region</th>
                    <th className="py-2 pr-4">Wrist</th>
                    <th className="py-2 pr-4">Start - End</th>
                    <th className="py-2 pr-4">Duration</th>
                    <th className="py-2 pr-4">Conf</th>
                    <th className="py-2">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {bullEvents.map((ev) => (
                    <tr key={ev.event_id}>
                      <td className="py-2 pr-4 font-mono">{ev.event_id}</td>
                      <td className="py-2 pr-4 font-semibold text-blue-600">{ev.tamer_id}</td>
                      <td className="py-2 pr-4">{ev.anatomical_region || ev.event_type}</td>
                      <td className="py-2 pr-4">{ev.wrist}</td>
                      <td className="py-2 pr-4">{ev.start_seconds.toFixed(1)}s - {(ev.end_seconds ?? ev.start_seconds).toFixed(1)}s</td>
                      <td className="py-2 pr-4">{(ev.duration_seconds ?? 0).toFixed(2)}s</td>
                      <td className="py-2 pr-4">{ev.confidence?.toFixed(2) ?? "—"}</td>
                      <td className="py-2"><Badge className={statusBadgeClass(ev.review_status)}>{ev.review_status}</Badge></td>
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
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">Bull-Wise Analytics</h1>
          <p className="text-xs text-slate-500">Session {sessionId} — session-scoped tracking IDs (not real-world identities)</p>
        </div>
        <div className="relative">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            value={globalFilter}
            onChange={(e) => setGlobalFilter(e.target.value)}
            placeholder="Search Bull ID..."
            className="rounded-lg border border-slate-300 bg-white py-2 pl-9 pr-3 text-xs dark:border-slate-700 dark:bg-slate-900"
          />
        </div>
      </div>

      {error && <div className="text-sm text-red-600">{error}</div>}

      <Card>
        <div className="overflow-x-auto">
          {bulls.length === 0 ? (
            <div className="p-6">
              <EmptyState title="No tracked bulls yet" description="Complete video analysis for this session to populate bull-wise analytics." />
            </div>
          ) : (
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-800/50 dark:text-slate-300">
                {table.getHeaderGroups().map((hg) => (
                  <tr key={hg.id}>
                    {hg.headers.map((header) => (
                      <th
                        key={header.id}
                        onClick={header.column.getToggleSortingHandler()}
                        className="cursor-pointer px-4 py-3 font-semibold"
                      >
                        <div className="flex items-center gap-1">
                          {flexRender(header.column.columnDef.header, header.getContext())}
                          {header.column.getCanSort() && <ArrowUpDown className="h-3 w-3 opacity-50" />}
                        </div>
                      </th>
                    ))}
                  </tr>
                ))}
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {table.getRowModel().rows.map((row) => (
                  <tr key={row.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    {row.getVisibleCells().map((cell) => (
                      <td key={cell.id} className="px-4 py-3">
                        {flexRender(cell.column.columnDef.cell, cell.getContext())}
                      </td>
                    ))}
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
