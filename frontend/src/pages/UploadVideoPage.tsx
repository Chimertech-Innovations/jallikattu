import React, { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { FileVideo, Play, Trash2, UploadCloud, X } from "lucide-react";
import { AnalysisConfiguration, VideoMetadata } from "@/types/api";
import { extractErrorMessage, sessionsApi, videosApi } from "@/services/apiClient";
import { useAppStore } from "@/stores/appStore";
import { Button, Card, CardHeader } from "@/components/ui";
import { formatBytes, formatDuration } from "@/utils/format";

export function UploadVideoPage() {
  const navigate = useNavigate();
  const { defaultConfig } = useAppStore();

  const [dragOver, setDragOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [uploadedVideo, setUploadedVideo] = useState<VideoMetadata | null>(null);
  const [config, setConfig] = useState<AnalysisConfiguration>(() => ({ ...defaultConfig }));
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleFile = async (file: File) => {
    setError(null);
    setUploading(true);
    setUploadPct(0);
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const meta = await videosApi.upload(file, setUploadPct, controller.signal);
      setUploadedVideo(meta);
      if (meta.duration_seconds >= 300) {
        setConfig((c) => ({
          ...c,
          preset: "fast",
          inference_fps: 2,
          processing_resolution: 416,
        }));
      }
    } catch (err) {
      setError(extractErrorMessage(err));
    } finally {
      setUploading(false);
      abortRef.current = null;
    }
  };

  const handleCancelUpload = () => {
    abortRef.current?.abort();
    setUploading(false);
    setUploadPct(0);
  };

  const handleDeleteUploaded = async () => {
    if (!uploadedVideo) return;
    try {
      await videosApi.delete(uploadedVideo.video_id);
      setUploadedVideo(null);
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  const handleStartAnalysis = async () => {
    if (!uploadedVideo) return;
    setStarting(true);
    setError(null);
    try {
      const created = await sessionsApi.create(uploadedVideo.video_id, config);
      await sessionsApi.start(created.metadata.session_id);
      navigate(`/sessions/${created.metadata.session_id}`);
    } catch (err) {
      setError(extractErrorMessage(err));
      setStarting(false);
    }
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
          Upload Jallikattu Video
        </h1>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Stream short clips or multi-hour recordings directly to local disk (MP4, AVI, MOV, MKV,
          WEBM).
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-900/50 dark:bg-red-950/40 dark:text-red-300">
          {error}
        </div>
      )}

      {!uploadedVideo ? (
        <Card className="p-8">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              const file = e.dataTransfer.files?.[0];
              if (file) handleFile(file);
            }}
            onClick={() => !uploading && fileInputRef.current?.click()}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-12 text-center transition-colors ${
              dragOver
                ? "border-emerald-500 bg-emerald-50/50 dark:bg-emerald-950/20"
                : "border-slate-300 hover:border-emerald-500 dark:border-slate-700"
            }`}
          >
            <UploadCloud className="h-12 w-12 text-emerald-600" />
            <h3 className="mt-3 text-base font-semibold">
              Drag & drop a Jallikattu video file here, or click to browse
            </h3>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              Supported formats: MP4, AVI, MOV, MKV, WEBM • Streamed directly to disk (&gt;1 GB
              supported)
            </p>
            <input
              ref={fileInputRef}
              type="file"
              accept=".mp4,.avi,.mov,.mkv,.webm,video/*"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleFile(file);
              }}
            />
          </div>

          {uploading && (
            <div className="mt-6 space-y-2">
              <div className="flex items-center justify-between text-xs font-medium">
                <span>Uploading and validating video metadata...</span>
                <span>{uploadPct}%</span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                <div
                  className="h-full bg-emerald-600 transition-all"
                  style={{ width: `${uploadPct}%` }}
                />
              </div>
              <div className="flex justify-end">
                <Button variant="outline" size="sm" onClick={handleCancelUpload}>
                  <X className="h-3.5 w-3.5" /> Cancel Upload
                </Button>
              </div>
            </div>
          )}
        </Card>
      ) : (
        <div className="space-y-6">
          <Card>
            <CardHeader
              title="Uploaded Video Metadata"
              subtitle={`Video ID: ${uploadedVideo.video_id}`}
              action={
                <Button variant="outline" size="sm" onClick={handleDeleteUploaded}>
                  <Trash2 className="h-3.5 w-3.5" /> Remove Video
                </Button>
              }
            />
            <div className="grid gap-5 p-5 md:grid-cols-3">
              <div className="overflow-hidden rounded-lg border border-slate-200 bg-black dark:border-slate-700">
                <img
                  src={videosApi.thumbnailUrl(uploadedVideo.video_id)}
                  alt={uploadedVideo.original_filename}
                  className="aspect-video w-full object-cover"
                />
              </div>
              <div className="grid grid-cols-2 gap-3 text-xs md:col-span-2 sm:grid-cols-3">
                <div>
                  <span className="text-slate-500">Filename</span>
                  <p className="mt-0.5 truncate font-semibold">
                    <FileVideo className="mr-1 inline h-3.5 w-3.5" />
                    {uploadedVideo.original_filename}
                  </p>
                </div>
                <div>
                  <span className="text-slate-500">File Size</span>
                  <p className="mt-0.5 font-semibold">{formatBytes(uploadedVideo.file_size_bytes)}</p>
                </div>
                <div>
                  <span className="text-slate-500">Duration</span>
                  <p className="mt-0.5 font-semibold">
                    {formatDuration(uploadedVideo.duration_seconds)}
                  </p>
                </div>
                <div>
                  <span className="text-slate-500">Resolution</span>
                  <p className="mt-0.5 font-semibold">
                    {uploadedVideo.width} × {uploadedVideo.height}
                  </p>
                </div>
                <div>
                  <span className="text-slate-500">Frame Rate (FPS)</span>
                  <p className="mt-0.5 font-semibold">{uploadedVideo.fps}</p>
                </div>
                <div>
                  <span className="text-slate-500">Total Frames</span>
                  <p className="mt-0.5 font-semibold">{uploadedVideo.total_frames}</p>
                </div>
              </div>
            </div>
            <div className="flex items-center justify-between border-t border-slate-100 px-5 py-4 dark:border-slate-800">
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Ready for AI detection: bulls, tamers, valid hump holds, foul holds &amp; cattle breed classification.
              </p>
              <Button size="lg" onClick={handleStartAnalysis} disabled={starting}>
                <Play className="h-4 w-4" />
                {starting ? "Starting Analysis..." : "Start Analysis"}
              </Button>
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
