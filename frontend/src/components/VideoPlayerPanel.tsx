import React, { useEffect, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  Maximize2,
  Pause,
  Play,
} from "lucide-react";
import { InteractionEvent } from "@/types/api";
import { formatDuration } from "@/utils/format";

interface VideoPlayerPanelProps {
  originalUrl: string;
  annotatedUrl: string | null;
  fps: number;
  durationSeconds: number;
  events: InteractionEvent[];
  seekTimestamp: number | null;
  onTimeUpdate?: (t: number) => void;
}

export function VideoPlayerPanel({
  originalUrl,
  annotatedUrl,
  fps,
  durationSeconds,
  events,
  seekTimestamp,
  onTimeUpdate,
}: VideoPlayerPanelProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [useAnnotated, setUseAnnotated] = useState(Boolean(annotatedUrl));
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(durationSeconds || 0);
  const [speed, setSpeed] = useState(1);

  useEffect(() => {
    if (annotatedUrl) {
      setUseAnnotated(true);
    }
  }, [annotatedUrl]);

  useEffect(() => {
    if (seekTimestamp != null && videoRef.current) {
      videoRef.current.currentTime = seekTimestamp;
      setCurrentTime(seekTimestamp);
    }
  }, [seekTimestamp]);

  const activeUrl = useAnnotated && annotatedUrl ? annotatedUrl : originalUrl;

  const togglePlay = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      v.play().catch(() => {});
      setPlaying(true);
    } else {
      v.pause();
      setPlaying(false);
    }
  };

  const stepFrame = (deltaFrames: number) => {
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    setPlaying(false);
    const step = 1 / Math.max(1, fps);
    const target = Math.min(duration || 999999, Math.max(0, v.currentTime + deltaFrames * step));
    v.currentTime = target;
    setCurrentTime(target);
  };

  const handleSpeedChange = (nextSpeed: number) => {
    setSpeed(nextSpeed);
    if (videoRef.current) {
      videoRef.current.playbackRate = nextSpeed;
    }
  };

  const handleFullscreen = () => {
    videoRef.current?.requestFullscreen?.().catch(() => {});
  };

  const switchSource = (annotated: boolean) => {
    const t = videoRef.current?.currentTime ?? currentTime;
    setUseAnnotated(annotated);
    window.setTimeout(() => {
      if (videoRef.current) {
        videoRef.current.currentTime = t;
        videoRef.current.playbackRate = speed;
      }
    }, 100);
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-xs dark:border-slate-700 dark:bg-slate-800">
          <button
            type="button"
            onClick={() => switchSource(false)}
            className={`rounded-md px-3 py-1 font-medium transition-colors ${
              !useAnnotated
                ? "bg-white text-slate-900 shadow-sm dark:bg-slate-900 dark:text-white"
                : "text-slate-600 dark:text-slate-400"
            }`}
          >
            Original Video
          </button>
          <button
            type="button"
            disabled={!annotatedUrl}
            onClick={() => switchSource(true)}
            className={`rounded-md px-3 py-1 font-medium transition-colors disabled:opacity-40 ${
              useAnnotated && annotatedUrl
                ? "bg-emerald-600 text-white shadow-sm"
                : "text-slate-600 dark:text-slate-400"
            }`}
          >
            Annotated Video
          </button>
        </div>

        <div className="text-xs font-mono text-slate-600 dark:text-slate-300">
          {formatDuration(currentTime)} / {formatDuration(duration)}
        </div>
      </div>

      <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-black dark:border-slate-800">
        <video
          ref={videoRef}
          src={activeUrl}
          className="aspect-video w-full bg-black object-contain"
          onTimeUpdate={(e) => {
            const t = e.currentTarget.currentTime;
            setCurrentTime(t);
            onTimeUpdate?.(t);
          }}
          onLoadedMetadata={(e) => {
            if (e.currentTarget.duration && Number.isFinite(e.currentTarget.duration)) {
              setDuration(e.currentTarget.duration);
            }
          }}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onEnded={() => setPlaying(false)}
          controls={false}
        />
      </div>

      {/* Seek bar with event markers */}
      <div className="space-y-1">
        <div className="relative flex items-center">
          <input
            type="range"
            min={0}
            max={duration || 1}
            step={0.05}
            value={Math.min(currentTime, duration || 1)}
            onChange={(e) => {
              const t = Number(e.target.value);
              if (videoRef.current) videoRef.current.currentTime = t;
              setCurrentTime(t);
            }}
            className="h-2 w-full cursor-pointer accent-emerald-600"
          />
        </div>
        {duration > 0 && events.length > 0 && (
          <div className="relative h-2.5 w-full rounded bg-slate-200 dark:bg-slate-800">
            {events.slice(0, 150).map((ev) => {
              const pct = Math.min(100, Math.max(0, (ev.start_seconds / duration) * 100));
              const isTrueFoul =
                ev.safety_review_flag &&
                (ev.anatomical_region === "bull_horn" ||
                  ev.anatomical_region === "bull_tail" ||
                  ev.anatomical_region === "bull_hind_legs");
              const isValidHump =
                ev.anatomical_region === "bull_hump" &&
                ev.event_type === "sustained_apparent_contact";
              const markerColor = isTrueFoul
                ? "bg-red-500"
                : isValidHump
                ? "bg-emerald-500"
                : "bg-amber-400/75";
              return (
                <button
                  key={ev.event_id}
                  type="button"
                  title={`${ev.event_id}: ${ev.bull_id} ↔ ${ev.tamer_id} (${ev.anatomical_region}) @ ${ev.start_seconds.toFixed(1)}s`}
                  onClick={() => {
                    if (videoRef.current) videoRef.current.currentTime = ev.start_seconds;
                    setCurrentTime(ev.start_seconds);
                  }}
                  style={{ left: `${pct}%` }}
                  className={`absolute top-0 h-2.5 w-1 -translate-x-1/2 rounded-full ${markerColor}`}
                />
              );
            })}
          </div>
        )}
      </div>

      {/* Transport Controls */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={togglePlay}
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 dark:bg-emerald-600 dark:hover:bg-emerald-700"
          >
            {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            {playing ? "Pause" : "Play"}
          </button>
          <button
            type="button"
            onClick={() => stepFrame(-1)}
            title="Previous frame"
            className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
          >
            <ChevronLeft className="inline h-3.5 w-3.5" /> -1f
          </button>
          <button
            type="button"
            onClick={() => stepFrame(1)}
            title="Next frame"
            className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
          >
            +1f <ChevronRight className="inline h-3.5 w-3.5" />
          </button>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <span className="text-slate-500">Speed:</span>
          {[0.25, 0.5, 1, 1.5, 2].map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => handleSpeedChange(s)}
              className={`rounded px-2 py-1 font-medium ${
                speed === s
                  ? "bg-emerald-600 text-white"
                  : "border border-slate-200 text-slate-600 dark:border-slate-700 dark:text-slate-300"
              }`}
            >
              {s}x
            </button>
          ))}
          <button
            type="button"
            onClick={handleFullscreen}
            title="Fullscreen"
            className="rounded-lg border border-slate-300 p-1.5 hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}
