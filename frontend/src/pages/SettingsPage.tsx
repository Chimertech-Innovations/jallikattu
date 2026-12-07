import React, { useEffect, useState } from "react";
import { CheckCircle2, Upload } from "lucide-react";
import { ModelsStatusResponse, SystemInfoResponse } from "@/types/api";
import { extractErrorMessage, systemApi } from "@/services/apiClient";
import { useAppStore } from "@/stores/appStore";
import { Badge, Button, Card, CardHeader } from "@/components/ui";
import { formatBytes } from "@/utils/format";

export function SettingsPage() {
  const { defaultConfig, setDefaultConfig } = useAppStore();
  const [models, setModels] = useState<ModelsStatusResponse | null>(null);
  const [sysInfo, setSysInfo] = useState<SystemInfoResponse | null>(null);
  const [storage, setStorage] = useState<Record<string, number> | null>(null);
  const [uploadingRole, setUploadingRole] = useState<"anatomy" | "foul" | "custom">("anatomy");
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    try {
      const [m, s, st] = await Promise.all([
        systemApi.models(),
        systemApi.systemInfo(),
        systemApi.storageStats(),
      ]);
      setModels(m);
      setSysInfo(s);
      setStorage(st);
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleModelUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    setUploadMsg(null);
    try {
      const res = await systemApi.uploadCustomModel(file, uploadingRole);
      setUploadMsg(`Uploaded ${res.filename} successfully.`);
      await loadAll();
    } catch (err) {
      setError(extractErrorMessage(err));
    }
  };

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Platform & Model Settings</h1>
        <p className="text-xs text-slate-500">
          Manage YOLOv8 models, custom bull/anatomy weights, thresholds, hardware device, and
          default overlay preferences.
        </p>
      </div>

      {error && (
        <div className="rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-700">
          {error}
        </div>
      )}
      {uploadMsg && (
        <div className="rounded-lg border border-emerald-300 bg-emerald-50 px-4 py-3 text-sm text-emerald-700">
          {uploadMsg}
        </div>
      )}

      <Card>
        <CardHeader
          title="Model Status & Custom Model Upload"
          subtitle="Upload models/best.pt (anatomy) or custom bull detection .pt weights"
        />
        <div className="space-y-4 p-5 text-xs">
          {models && (
            <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-5">
              {[
                models.object_model,
                models.pose_model,
                models.anatomy_model,
                ...(models.foul_model ? [models.foul_model] : []),
                ...(models.breed_model ? [models.breed_model] : []),
              ].map((m) => (
                <div
                  key={m.role}
                  className="rounded-lg border border-slate-200 p-3 dark:border-slate-700"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold capitalize">{m.role}</span>
                    <Badge
                      className={
                        m.available
                          ? "border-emerald-500/30 bg-emerald-500/15 text-emerald-700"
                          : "border-amber-500/30 bg-amber-500/15 text-amber-700"
                      }
                    >
                      {m.available ? (
                        <>
                          <CheckCircle2 className="mr-1 h-3 w-3" /> Loaded
                        </>
                      ) : (
                        "Missing"
                      )}
                    </Badge>
                  </div>
                  <p className="mt-1 font-mono text-[11px]">{m.name}</p>
                  {Object.keys(m.class_names).length > 0 && (
                    <p className="mt-1 text-[11px] text-slate-500">
                      Classes: {Object.values(m.class_names).slice(0, 6).join(", ")}
                      {Object.keys(m.class_names).length > 6 ? "…" : ""}
                    </p>
                  )}
                  {m.error && <p className="mt-1 text-[11px] text-amber-600">{m.error}</p>}
                </div>
              ))}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-3 rounded-lg border border-dashed border-slate-300 p-4 dark:border-slate-700">
            <select
              value={uploadingRole}
              onChange={(e) => setUploadingRole(e.target.value as "anatomy" | "foul" | "custom")}
              className="rounded border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-900"
            >
              <option value="anatomy">Horn &amp; Anatomy Model (models/best.pt)</option>
              <option value="foul">Foul Detection Model (models/foul_model.pt)</option>
              <option value="custom">Custom Object/Bull Model (models/custom/)</option>
            </select>
            <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-emerald-600 px-3 py-1.5 font-medium text-white hover:bg-emerald-700">
              <Upload className="h-3.5 w-3.5" /> Select .pt / .pth File
              <input type="file" accept=".pt,.pth" className="hidden" onChange={handleModelUpload} />
            </label>
          </div>
        </div>
      </Card>

      <Card>
        <CardHeader
          title="Default Inference & Tracking Preferences"
          subtitle="Saved locally and applied to new video uploads"
        />
        <div className="grid gap-4 p-5 text-xs sm:grid-cols-2 lg:grid-cols-3">
          <div>
            <label className="font-medium">Object Detector Model</label>
            <select
              value={defaultConfig.object_model_name}
              onChange={(e) =>
                setDefaultConfig((c) => ({ ...c, object_model_name: e.target.value }))
              }
              className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-900"
            >
              <option value="yolov8n.pt">yolov8n.pt (Default COCO)</option>
              {models?.custom_models.map((cm) => (
                <option key={cm} value={cm}>
                  {cm}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="font-medium">Compute Device</label>
            <select
              value={defaultConfig.device}
              onChange={(e) =>
                setDefaultConfig((c) => ({
                  ...c,
                  device: e.target.value as "auto" | "cpu" | "cuda",
                }))
              }
              className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-900"
            >
              <option value="auto">Auto (CUDA if available)</option>
              <option value="cpu">CPU</option>
              <option value="cuda" disabled={!sysInfo?.cuda_available}>
                CUDA GPU {sysInfo?.cuda_available ? `(${sysInfo.gpu_name})` : "(Unavailable)"}
              </option>
            </select>
          </div>
          <div>
            <label className="font-medium">Default Tracker</label>
            <select
              value={defaultConfig.tracker}
              onChange={(e) =>
                setDefaultConfig((c) => ({
                  ...c,
                  tracker: e.target.value as "bytetrack" | "botsort",
                }))
              }
              className="mt-1 w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 dark:border-slate-700 dark:bg-slate-900"
            >
              <option value="bytetrack">ByteTrack</option>
              <option value="botsort">BoT-SORT</option>
            </select>
          </div>
          <div>
            <label className="font-medium">
              Object Confidence ({defaultConfig.object_conf.toFixed(2)})
            </label>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={defaultConfig.object_conf}
              onChange={(e) =>
                setDefaultConfig((c) => ({ ...c, object_conf: Number(e.target.value) }))
              }
              className="mt-2 w-full accent-emerald-600"
            />
          </div>
          <div>
            <label className="font-medium">
              Pose Confidence ({defaultConfig.pose_conf.toFixed(2)})
            </label>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={defaultConfig.pose_conf}
              onChange={(e) =>
                setDefaultConfig((c) => ({ ...c, pose_conf: Number(e.target.value) }))
              }
              className="mt-2 w-full accent-emerald-600"
            />
          </div>
          <div>
            <label className="font-medium">
              Anatomy Confidence ({defaultConfig.anatomy_conf.toFixed(2)})
            </label>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={defaultConfig.anatomy_conf}
              onChange={(e) =>
                setDefaultConfig((c) => ({ ...c, anatomy_conf: Number(e.target.value) }))
              }
              className="mt-2 w-full accent-emerald-600"
            />
          </div>
          <div>
            <label className="font-medium">Default Inference FPS</label>
            <input
              type="number"
              min={1}
              max={60}
              value={defaultConfig.inference_fps}
              onChange={(e) =>
                setDefaultConfig((c) => ({ ...c, inference_fps: Number(e.target.value) || 10 }))
              }
              className="mt-1 w-full rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700"
            />
          </div>
          <div>
            <label className="font-medium">Processing Resolution (px)</label>
            <input
              type="number"
              min={320}
              max={1920}
              step={64}
              value={defaultConfig.processing_resolution}
              onChange={(e) =>
                setDefaultConfig((c) => ({
                  ...c,
                  processing_resolution: Number(e.target.value) || 960,
                }))
              }
              className="mt-1 w-full rounded border border-slate-300 bg-transparent px-2.5 py-1.5 dark:border-slate-700"
            />
          </div>
        </div>
      </Card>

      {storage && (
        <Card>
          <CardHeader title="Local Storage Management" subtitle="Offline disk footprint" />
          <div className="grid grid-cols-2 gap-4 p-5 text-xs sm:grid-cols-4">
            <div>
              <span className="text-slate-500">Uploaded Videos ({storage.video_count})</span>
              <p className="font-semibold">{formatBytes(storage.uploads_bytes || 0)}</p>
            </div>
            <div>
              <span className="text-slate-500">Annotated Videos</span>
              <p className="font-semibold">{formatBytes(storage.processed_bytes || 0)}</p>
            </div>
            <div>
              <span className="text-slate-500">Sessions ({storage.session_count})</span>
              <p className="font-semibold">{formatBytes(storage.sessions_bytes || 0)}</p>
            </div>
            <div>
              <span className="text-slate-500">Disk Free</span>
              <p className="font-semibold text-emerald-600">{storage.disk_free_gb} GB</p>
            </div>
          </div>
        </Card>
      )}
    </div>
  );
}
