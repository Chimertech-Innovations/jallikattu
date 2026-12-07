# Jallikattu AI — Intelligent Event Video Analytics Platform

Offline-first full-stack AI video analytics platform for Jallikattu events built with **FastAPI**, **Ultralytics YOLOv8 / YOLOv8-Pose**, **ByteTrack / BoT-SORT**, **OpenCV / FFmpeg**, and **React + TypeScript + Tailwind CSS**.

---

## Core Capabilities

- **Streaming Video Upload**: Chunked disk streaming for MP4, AVI, MOV, MKV, and WEBM (>1 GB supported without loading videos into RAM), decodability verification, metadata extraction, and JPEG thumbnail generation.
- **Multi-Model Inference**:
  - `models/yolov8n.pt` (or custom `.pt` model): Detects people and cattle (temporary `cow` proxy or custom Jallikattu bull model).
  - `models/yolov8n-pose.pt`: Extracts all 17 COCO keypoints with distinct left/right wrist indicators and confidence gating (never fabricates occluded wrists).
  - `models/best.pt` (optional custom anatomy model): Dynamically reads `model.names` (`bull_hump`, `bull_horn`, `bull_tail`, `bull_hind_legs`). Continues operating cleanly if `best.pt` is missing while clearly notifying the UI.
- **Persistent Multi-Object Tracking**: Session-scoped IDs (`B-0001...`, `T-0001...`) via ByteTrack (default) or BoT-SORT, spectator exclusion regions, camera shot-change reconciliation, and duplicate candidate flagging.
- **Arena & Directional Counting**: Interactive polygon/line editor for Arena ROI, Bull Entry/Exit crossing lines, spectator/logo exclusions, and optional planar meter calibration.
- **Interaction & Safety Analysis**: Temporal consistency wrist-to-anatomy proximity/contact state machine distinguishing `person_near_bull`, `possible_anatomical_contact`, `sustained_apparent_contact`, `general_bull_contact`, and `uncertain_interaction`, plus horn/tail/hind-leg/crowd safety review flags and manual review workflow.
- **Offline Storage & Exports**: Atomic local file storage (`storage/sessions/<id>/`) with JSONL logs, CSV, Excel (`.xlsx`), JSON, printable reports, and H.264 annotated video streaming with HTTP 206 Range seeking.

---

## Installation & Quick Start (Windows)

1. Run setup (installs dependencies, verifies FFmpeg, creates storage folders, downloads `yolov8n.pt` and `yolov8n-pose.pt`):
   ```bat
   scripts\setup.bat
   ```
2. *(Optional)* Place your custom bull anatomy model at `models\best.pt` (or upload it via the **Settings** page in the UI).
3. Start the platform:
   ```bat
   scripts\start.bat
   ```
4. Open:
   - **Frontend**: http://localhost:5173
   - **Backend**: http://localhost:8000
   - **Swagger API Docs**: http://localhost:8000/docs

### Linux / macOS
```bash
chmod +x scripts/setup.sh scripts/start.sh
./scripts/setup.sh
./scripts/start.sh
```

---

## Processing Presets & Trade-offs

| Preset | Resolution | Inference Sampling | Trade-off |
|---|---|---|---|
| **Fast** | ≤ 640 px | ≤ 6 FPS | Highest throughput for long multi-hour recordings on CPU; lower sensitivity for small wrists/anatomy |
| **Balanced** | 960 px | 10 FPS | Recommended balance between contact temporal resolution and processing speed |
| **Detailed** | ≥ 1024 px | ≥ 15 FPS | Highest spatial & temporal fidelity for close-range wrist/anatomy contact; slowest on CPU |

All enabled models run under every preset — models are never silently skipped.

---

## Database Readiness (Future Supabase PostgreSQL Migration)

All persistence is isolated behind `BaseRepository` (`backend/app/repositories/base_repository.py`) and currently implemented by `LocalRepository` (`backend/app/repositories/local_repository.py`).

To migrate to **Supabase PostgreSQL** in a future version without modifying AI inference or React UI code:
1. Create a `SupabaseRepository(BaseRepository)` class in `backend/app/repositories/supabase_repository.py` using `asyncpg` / `psycopg` or `supabase-py`.
2. Map:
   - `videos` table → `VideoMetadata`
   - `sessions` table → `SessionMetadata` + JSONB `configuration` + JSONB `summary` + `progress`
   - `bulls` & `tamers` tables → `BullRecord` & `TamerRecord` keyed by `(session_id, bull_id/tamer_id)`
   - `interaction_events` & `review_events` tables → `InteractionEvent` & `ReviewEventRecord`
   - Supabase Storage buckets → video files, annotated outputs, thumbnails, and event screenshots.
3. Swap `get_repository()` in `backend/app/repositories/local_repository.py` (or via environment flag `STORAGE_BACKEND=supabase`) to return `SupabaseRepository`.

---

## Known Limitations

- **Generic Cattle Proxy**: When using the default `models/yolov8n.pt`, cattle are detected via the COCO `cow` class. In crowded scenes with non-bull livestock or partial occlusions, a dedicated custom Jallikattu bull model should be uploaded in **Settings**.
- **Custom Bull Anatomy Dependency**: Hump, horn, tail, and hind-leg contact localization requires `models/best.pt`. Without it, only general bull bounding-box proximity/contact and human wrist pose are analyzed.
- **CPU Inference Speed**: Without an NVIDIA CUDA GPU, high-resolution multi-hour video processing runs slower than real-time; use the **Fast** preset (`640px`, `6 FPS`) for long recordings on CPU.
- **Tracking IDs ≠ Verified Identities**: `B-0001` and `T-0001` are session-scoped visual tracking IDs and do not represent verified real-world identities across camera cuts or long occlusions.
- **Planar Distance Approximation**: Metric distances (`m`) are approximate 2D planar estimates available only when valid calibration points are configured.
