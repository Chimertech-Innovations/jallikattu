import React, { useRef, useState } from "react";
import { ArenaConfiguration, LineRegion, Point2D, PolygonRegion } from "@/types/api";
import { Button } from "@/components/ui";
import { Trash2 } from "lucide-react";

type ToolMode =
  | "arena_roi"
  | "entry_line"
  | "exit_line"
  | "spectator_exclusion"
  | "logo_exclusion"
  | "calibration";

interface ArenaConfigEditorProps {
  thumbnailUrl: string;
  arena: ArenaConfiguration;
  onChange: (next: ArenaConfiguration) => void;
  compact?: boolean;
}

export function ArenaConfigEditor({
  thumbnailUrl,
  arena,
  onChange,
  compact = false,
}: ArenaConfigEditorProps) {
  const [tool, setTool] = useState<ToolMode>("arena_roi");
  const [draftPoints, setDraftPoints] = useState<Point2D[]>([]);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const handleCanvasClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const y = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    const pt: Point2D = { x: Number(x.toFixed(4)), y: Number(y.toFixed(4)) };

    if (tool === "entry_line" || tool === "exit_line") {
      const nextPts = [...draftPoints, pt];
      if (nextPts.length === 2) {
        const line: LineRegion = {
          id: tool,
          name: tool === "entry_line" ? "Bull Entry Line" : "Bull Exit Line",
          enabled: true,
          start: nextPts[0],
          end: nextPts[1],
          direction: "any",
        };
        onChange({
          ...arena,
          [tool]: line,
        });
        setDraftPoints([]);
      } else {
        setDraftPoints(nextPts);
      }
      return;
    }

    if (tool === "calibration") {
      const nextPts = [...draftPoints, pt];
      if (nextPts.length === 2) {
        onChange({
          ...arena,
          calibration: {
            enabled: true,
            point_a: nextPts[0],
            point_b: nextPts[1],
            real_distance_meters: arena.calibration.real_distance_meters ?? 5.0,
          },
        });
        setDraftPoints([]);
      } else {
        setDraftPoints(nextPts);
      }
      return;
    }

    setDraftPoints((prev) => [...prev, pt]);
  };

  const commitPolygon = () => {
    if (draftPoints.length < 3) return;
    const poly: PolygonRegion = {
      id: `${tool}-${Date.now()}`,
      name:
        tool === "arena_roi"
          ? "Arena ROI"
          : tool === "spectator_exclusion"
          ? "Spectator Exclusion"
          : "Logo Exclusion",
      enabled: true,
      points: draftPoints,
    };
    if (tool === "arena_roi") {
      onChange({ ...arena, arena_roi: poly });
    } else if (tool === "spectator_exclusion") {
      onChange({
        ...arena,
        spectator_exclusions: [...arena.spectator_exclusions, poly],
      });
    } else if (tool === "logo_exclusion") {
      onChange({
        ...arena,
        logo_exclusions: [...arena.logo_exclusions, poly],
      });
    }
    setDraftPoints([]);
  };

  const toSvgPoints = (pts: Point2D[]) =>
    pts.map((p) => `${p.x * 1000},${p.y * 562.5}`).join(" ");

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-1.5">
        {(
          [
            ["arena_roi", "Arena ROI"],
            ["entry_line", "Entry Line"],
            ["exit_line", "Exit Line"],
            ["spectator_exclusion", "Spectator Zone"],
            ["logo_exclusion", "Logo Exclusion"],
            ["calibration", "Calibration"],
          ] as Array<[ToolMode, string]>
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => {
              setTool(key);
              setDraftPoints([]);
            }}
            className={`rounded-md px-2.5 py-1 text-xs font-medium border transition-colors ${
              tool === key
                ? "border-emerald-600 bg-emerald-600 text-white"
                : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
        <span>
          {tool === "entry_line" || tool === "exit_line" || tool === "calibration"
            ? "Click 2 points on the frame to define the line."
            : "Click 3+ vertices on the frame, then click Finish Polygon."}
        </span>
        {(tool === "arena_roi" ||
          tool === "spectator_exclusion" ||
          tool === "logo_exclusion") &&
          draftPoints.length >= 3 && (
            <Button type="button" size="sm" onClick={commitPolygon}>
              Finish Polygon ({draftPoints.length} pts)
            </Button>
          )}
      </div>

      <div
        ref={containerRef}
        onClick={handleCanvasClick}
        className={`relative w-full cursor-crosshair overflow-hidden rounded-lg border border-slate-300 bg-slate-950 dark:border-slate-700 ${
          compact ? "aspect-video" : "aspect-video max-h-[420px]"
        }`}
      >
        <img
          src={thumbnailUrl}
          alt="Arena frame reference"
          className="h-full w-full select-none object-fill opacity-90"
          draggable={false}
        />
        <svg
          viewBox="0 0 1000 562.5"
          preserveAspectRatio="none"
          className="pointer-events-none absolute inset-0 h-full w-full"
        >
          {arena.arena_roi && arena.arena_roi.enabled && arena.arena_roi.points.length >= 3 && (
            <polygon
              points={toSvgPoints(arena.arena_roi.points)}
              fill="rgba(16, 185, 129, 0.14)"
              stroke="#10B981"
              strokeWidth="4"
            />
          )}

          {arena.spectator_exclusions.map(
            (poly) =>
              poly.enabled && (
                <polygon
                  key={poly.id}
                  points={toSvgPoints(poly.points)}
                  fill="rgba(59, 130, 246, 0.18)"
                  stroke="#3B82F6"
                  strokeWidth="3"
                />
              )
          )}

          {arena.logo_exclusions.map(
            (poly) =>
              poly.enabled && (
                <polygon
                  key={poly.id}
                  points={toSvgPoints(poly.points)}
                  fill="rgba(100, 116, 139, 0.30)"
                  stroke="#94A3B8"
                  strokeWidth="3"
                />
              )
          )}

          {arena.entry_line && arena.entry_line.enabled && (
            <line
              x1={arena.entry_line.start.x * 1000}
              y1={arena.entry_line.start.y * 562.5}
              x2={arena.entry_line.end.x * 1000}
              y2={arena.entry_line.end.y * 562.5}
              stroke="#06B6D4"
              strokeWidth="5"
            />
          )}

          {arena.exit_line && arena.exit_line.enabled && (
            <line
              x1={arena.exit_line.start.x * 1000}
              y1={arena.exit_line.start.y * 562.5}
              x2={arena.exit_line.end.x * 1000}
              y2={arena.exit_line.end.y * 562.5}
              stroke="#F59E0B"
              strokeWidth="5"
            />
          )}

          {arena.calibration.enabled &&
            arena.calibration.point_a &&
            arena.calibration.point_b && (
              <line
                x1={arena.calibration.point_a.x * 1000}
                y1={arena.calibration.point_a.y * 562.5}
                x2={arena.calibration.point_b.x * 1000}
                y2={arena.calibration.point_b.y * 562.5}
                stroke="#EF4444"
                strokeWidth="4"
                strokeDasharray="10 6"
              />
            )}

          {draftPoints.length > 0 && (
            <>
              <polyline
                points={toSvgPoints(draftPoints)}
                fill="none"
                stroke="#FFFFFF"
                strokeWidth="3"
                strokeDasharray="6 4"
              />
              {draftPoints.map((pt, idx) => (
                <circle
                  key={idx}
                  cx={pt.x * 1000}
                  cy={pt.y * 562.5}
                  r="6"
                  fill="#10B981"
                  stroke="#FFFFFF"
                  strokeWidth="2"
                />
              ))}
            </>
          )}
        </svg>
      </div>

      {/* Configured Regions & Toggle Controls */}
      <div className="grid gap-2 text-xs sm:grid-cols-2">
        <div className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 dark:border-slate-700">
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={Boolean(arena.arena_roi?.enabled)}
              disabled={!arena.arena_roi}
              onChange={(e) =>
                arena.arena_roi &&
                onChange({
                  ...arena,
                  arena_roi: { ...arena.arena_roi, enabled: e.target.checked },
                })
              }
            />
            <span>Arena ROI {arena.arena_roi ? `(${arena.arena_roi.points.length} pts)` : "(unset)"}</span>
          </label>
          {arena.arena_roi && (
            <button
              type="button"
              onClick={() => onChange({ ...arena, arena_roi: null })}
              className="text-slate-400 hover:text-red-500"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        <div className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 dark:border-slate-700">
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={Boolean(arena.entry_line?.enabled)}
              disabled={!arena.entry_line}
              onChange={(e) =>
                arena.entry_line &&
                onChange({
                  ...arena,
                  entry_line: { ...arena.entry_line, enabled: e.target.checked },
                })
              }
            />
            <span>Entry Line {arena.entry_line ? "(set)" : "(unset)"}</span>
          </label>
          {arena.entry_line && (
            <div className="flex items-center gap-1.5">
              <select
                value={arena.entry_line.direction}
                onChange={(e) =>
                  arena.entry_line &&
                  onChange({
                    ...arena,
                    entry_line: {
                      ...arena.entry_line,
                      direction: e.target.value as LineRegion["direction"],
                    },
                  })
                }
                className="rounded border border-slate-300 bg-transparent px-1 py-0.5 text-[11px] dark:border-slate-600"
              >
                <option value="any">Any dir</option>
                <option value="left_to_right">L → R</option>
                <option value="right_to_left">R → L</option>
                <option value="top_to_bottom">T → B</option>
                <option value="bottom_to_top">B → T</option>
              </select>
              <button
                type="button"
                onClick={() => onChange({ ...arena, entry_line: null })}
                className="text-slate-400 hover:text-red-500"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>

        <div className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 dark:border-slate-700">
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={Boolean(arena.exit_line?.enabled)}
              disabled={!arena.exit_line}
              onChange={(e) =>
                arena.exit_line &&
                onChange({
                  ...arena,
                  exit_line: { ...arena.exit_line, enabled: e.target.checked },
                })
              }
            />
            <span>Exit Line {arena.exit_line ? "(set)" : "(unset)"}</span>
          </label>
          {arena.exit_line && (
            <button
              type="button"
              onClick={() => onChange({ ...arena, exit_line: null })}
              className="text-slate-400 hover:text-red-500"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        <div className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 dark:border-slate-700">
          <span>
            Exclusions: {arena.spectator_exclusions.length} spectator,{" "}
            {arena.logo_exclusions.length} logo
          </span>
          {(arena.spectator_exclusions.length > 0 || arena.logo_exclusions.length > 0) && (
            <button
              type="button"
              onClick={() =>
                onChange({ ...arena, spectator_exclusions: [], logo_exclusions: [] })
              }
              className="text-xs text-red-500 hover:underline"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {arena.calibration.point_a && arena.calibration.point_b && (
        <div className="flex items-center gap-3 rounded-lg border border-slate-200 px-3 py-2 text-xs dark:border-slate-700">
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={arena.calibration.enabled}
              onChange={(e) =>
                onChange({
                  ...arena,
                  calibration: { ...arena.calibration, enabled: e.target.checked },
                })
              }
            />
            <span>Planar Calibration (m):</span>
          </label>
          <input
            type="number"
            min={0.5}
            step={0.5}
            value={arena.calibration.real_distance_meters ?? 5}
            onChange={(e) =>
              onChange({
                ...arena,
                calibration: {
                  ...arena.calibration,
                  real_distance_meters: Number(e.target.value) || 1,
                },
              })
            }
            className="w-20 rounded border border-slate-300 bg-transparent px-2 py-0.5 dark:border-slate-600"
          />
          <button
            type="button"
            onClick={() =>
              onChange({
                ...arena,
                calibration: {
                  enabled: false,
                  point_a: null,
                  point_b: null,
                  real_distance_meters: null,
                },
              })
            }
            className="ml-auto text-red-500 hover:underline"
          >
            Remove
          </button>
        </div>
      )}
    </div>
  );
}
