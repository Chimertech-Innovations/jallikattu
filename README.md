---
title: Jallikattu
emoji: 🐂
colorFrom: green
colorTo: red
sdk: gradio
sdk_version: 5.23.3
app_file: app.py
pinned: false
---

# Jallikattu AI — Intelligent Event Video Analytics Platform

Full-stack AI video analytics platform for **Jallikattu** events built with **FastAPI**, **ONNX Runtime (CPU)**, **YOLOv8 / YOLOv8-Pose**, **RF-DETR**, **DINOv2-Small**, **ByteTrack / BoT-SORT**, **OpenCV / FFmpeg**, and **React + TypeScript + Tailwind CSS**.

The platform automatically detects bulls, tamers, valid hump holds, invalid/foul holds (tail, leg, horn), native cattle breeds, arena events, and winner scores, and generates synchronized H.264 event clips and downloadable reports.

---

## Table of Contents

1. [System Architecture & Connection](#1-system-architecture--connection)
2. [Detections & Analytics Capabilities](#2-detections--analytics-capabilities)
3. [AI Models & Specifications](#3-ai-models--specifications)
4. [Local Setup (Backend & Frontend)](#4-local-setup-backend--frontend)
5. [Frontend ↔ Backend Connection](#5-frontend--backend-connection)
6. [Cloud Deployment (Vercel + Render)](#6-cloud-deployment-vercel--render)
7. [Hardware & Processor Requirements](#7-hardware--processor-requirements)
8. [Verification & Tests](#8-verification--tests)

---

## 1. System Architecture & Connection

```text
┌─────────────────────────────────────┐         HTTP REST (/api/*)         ┌──────────────────────────────────────────┐
│  Frontend (React + Vite + Tailwind) │ ◄────────────────────────────────► │   Backend (FastAPI + Uvicorn, :8000)     │
│  Local: http://127.0.0.1:5173       │         WebSocket (/ws/*)          │   • Video Ingestion & H.264 Clipping     │
│  Cloud: Vercel (VITE_API_BASE_URL)  │ ◄────────────────────────────────► │   • ONNX Runtime Multi-Model Pipeline    │
└─────────────────────────────────────┘                                    │   • ByteTrack / BoT-SORT Tracker         │
                                                                           │   • Hold/Foul, Breed & Winner Engines  │
                                                                           │   • Local Atomic Storage (./storage)   │
                                                                           └──────────────────────────────────────────┘
```

### Repository Layout

```text
Jallikattu/
├── backend/
│   ├── app/
│   │   ├── api/            # REST endpoints (videos, sessions, system) & WebSocket progress
│   │   ├── analytics/      # Interaction/hold-foul engine, arena, safety, winner, report generator
│   │   ├── inference/      # ONNX runners: YOLOv8, YOLOv8-Pose, RF-DETR anatomy, DINOv2 breed
│   │   ├── repositories/   # Storage abstraction (LocalRepository, ready for Supabase/Postgres)
│   │   ├── services/       # Background job manager & system diagnostics
│   │   ├── tracking/       # Bull & tamer trackers (ByteTrack / BoT-SORT)
│   │   └── video/          # Frame processor, overlay renderer, H.264 clip & video writer
│   ├── tests/              # Pytest unit & integration suite (26 tests)
│   ├── Dockerfile          # Production container for Render / Docker
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/     # Video player, arena ROI editor, charts, UI primitives
│   │   ├── hooks/          # Real-time WebSocket progress hook
│   │   ├── pages/          # Dashboard, Upload, Workspace, Bulls, Tamers, Events, Winners, Reports, Settings
│   │   └── services/       # Axios API client (VITE_API_BASE_URL aware)
│   ├── vercel.json         # SPA routing configuration for Vercel
│   └── vite.config.ts      # Dev server & /api, /ws proxy to backend :8000
├── models/                 # ONNX weights (tracked via Git LFS) & label/class configs
├── scripts/                # Windows (.bat) and Linux/macOS (.sh) setup & launch scripts
├── render.yaml             # Render backend deployment blueprint
└── .env.example            # Backend environment configuration template
```

---

## 2. Detections & Analytics Capabilities

### A. Entity Detection & Multi-Object Tracking
- **Bulls (`B-0001`, `B-0002`, ...)**: Detected via YOLOv8 ONNX (`cow` class + close-up/rear-view fallback via `bull_hump`/`bull_tail`/`bull_hind_legs` anatomy synthesis when a bull is filmed from behind or tightly framed).
- **Tamers (`T-0001`, `T-0002`, ...)**: Detected via YOLOv8 ONNX (`person` class) with 17-keypoint COCO human pose estimation (`left_wrist`, `right_wrist`, elbows, shoulders, hips).
- **Tracking**: Persistent session-scoped tracking using **ByteTrack** (default) or **BoT-SORT**, with spectator exclusion zones and shot-change reconciliation.

### B. Bull-Holding & Foul Detection (4 Separated Categories)
Using **YOLOv8-Pose** wrist keypoints + **RF-DETR** bull anatomy bounding boxes (`bull_hump`, `bull_tail`, `bull_hind_legs`, `bull_horn`), the interaction state machine classifies every tamer-bull hold into four distinct categories:

| Category | Action Label | Classification | Rule / Anatomical Target |
|---|---|---|---|
| **Hump Hold** | `hump_hold_valid` | **Valid Hold** | Tamer wrist/hand contacts or grips `bull_hump` |
| **Tail Hold** | `tail_hold_foul` | **Invalid / Foul** | Tamer wrist/hand grabs or pulls `bull_tail` |
| **Leg Hold** | `leg_hold_foul` | **Invalid / Foul** | Tamer wrist/hand holds `bull_hind_legs` |
| **Horn Hold** | `horn_hold_foul` | **Invalid / Foul** | Tamer wrist/hand grabs `bull_horn` |

Each detected hold event records:
- Bull ID, Tamer ID, start/end timestamps, duration, and confidence score
- Exact event thumbnail screenshot
- Synchronized **H.264 MP4 event clip** (playable directly in the browser)
- Manual judge review status (`pending`, `confirmed`, `rejected`, `needs_review`)

### C. Cattle Breed Classification
Each tracked bull's best crop is classified using the two-stage **DINOv2-Small + Linear Classifier** ONNX pipeline into **5 classes**:

| Class ID | Breed |
|---|---|
| `0` | **Other** |
| `1` | **Bargur** |
| `2` | **Kangayam** |
| `3` | **Pulikulam** |
| `4` | **Umblachery** |

### D. Arena, Safety & Winner Analytics
- **Arena & Vaadivaasal**: Interactive polygon ROI, entry/exit crossing lines, spectator/logo exclusion masks, and optional planar meter calibration.
- **Safety Flags**: Flags horn/tail/hind-leg foul interactions, crowd congestion, and tamer falls/knockdowns for judge review.
- **Winner Analysis**: Computes bull vs. tamer scoring based on valid hump hold duration, distance/arena survival, and foul disqualifications, with judge override & verification support.
- **Exports**: Downloadable **CSV**, **Excel (`.xlsx`)**, **JSON**, and annotated H.264 video with HTTP 206 Range seeking.

---

## 3. AI Models & Specifications

All production models run on **ONNX Runtime (CPU)** and are stored in `models/` via **Git LFS** (raw PyTorch `.pt`/`.pth` weights are excluded via `.gitignore`).

| Model | File Path | Input | Output / Classes | Role in Pipeline |
|---|---|---|---|---|
| **YOLOv8n (416 / 320)** | `models/yolov8n_416.onnx`<br>`models/yolov8n_320.onnx` | `416×416` or `320×320` RGB | `person`, `cow` (bull) | Fast bull & tamer bounding-box detection |
| **YOLOv8n-Pose** | `models/yolov8n-pose_320.onnx` | `320×320` RGB | 17 COCO keypoints per tamer | Left/right wrist & limb localization for hold detection |
| **RF-DETR Large v1** | `models/rfdetr_large_v1.onnx`<br>`models/rfdetr_large_v1.labels.json` | RGB frame (`560×560` ONNX) | `0: bull_hind_legs`<br>`1: bull_horn`<br>`2: bull_hump`<br>`3: bull_tail` | High-precision bull anatomy localization for valid hump vs. foul (tail/leg/horn) holds |
| **DINOv2-Small Encoder** | `models/breed_classifier/models/dinov2_encoder.onnx` | `224×224` RGB (ImageNet norm) | 384-D L2-normalized CLS embedding | Visual feature extraction on bull crops |
| **Breed Classifier Head** | `models/breed_classifier/models/breed_classifier.onnx`<br>`models/breed_classifier/config/class_mapping.json` | 384-D embedding | 5-class logits (`Other`, `Bargur`, `Kangayam`, `Pulikulam`, `Umblachery`) | Sequential cattle breed classification |

### Model Validation & CPU Performance Summary
- **DINOv2-Small Breed Classifier**:
  - **100%** prediction agreement with original PyTorch pipeline on 47-image validation set
  - **78.72%** test accuracy across 5 classes
  - **~97.6 ms** average end-to-end latency per bull crop on CPU
- **15-Second Video End-to-End CPU Benchmark** (default `2.0 FPS` sampling, `416 px`, ONNX CPU):
  - Processes **~30 sampled frames** in **~12–18 seconds** on a standard 4-core CPU (depending on crowd density and clip extraction count).
- **Custom Model Upload**: You can upload updated `.onnx` or `.pt` models directly through the **Settings** page (`POST /api/models/upload`).

---

## 4. Local Setup (Backend & Frontend)

### Prerequisites
- **Git + Git LFS** (required to download the `.onnx` model weights)
- **Python 3.11+**
- **Node.js 18+** and **npm**
- **FFmpeg** (automatically resolved from system `PATH` or bundled `imageio-ffmpeg`)

### Step 1: Clone the Repository (with LFS Models)
```bash
git clone https://github.com/Chimertech-Innovations/jallikattu.git
cd jallikattu
git lfs pull
```
*(Verify that `models/rfdetr_large_v1.onnx` and `models/breed_classifier/models/dinov2_encoder.onnx` are full binary files, not small pointer text files.)*

### Option A: One-Click Scripts (Recommended)

**Windows:**
```bat
scripts\setup.bat
scripts\start.bat
```

**Linux / macOS:**
```bash
chmod +x scripts/setup.sh scripts/start.sh
./scripts/setup.sh
./scripts/start.sh
```

### Option B: Manual Setup

#### 1. Backend Setup (FastAPI)
```bash
# From project root (d:\Jallikattu)
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install Python dependencies
pip install -r backend/requirements.txt

# Copy environment template
cp .env.example .env

# Run the FastAPI server
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Backend API: `http://127.0.0.1:8000`
- Interactive Swagger Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/health`

#### 2. Frontend Setup (React + Vite)
Open a second terminal:
```bash
cd frontend
npm install
npm run dev
```
- Frontend App: `http://127.0.0.1:5173`

---

## 5. Frontend ↔ Backend Connection

### How It Connects Locally (Development)
In local development, `VITE_API_BASE_URL` is left empty. `frontend/vite.config.ts` automatically proxies all API and WebSocket traffic to the FastAPI backend on port `8000`:
- `http://127.0.0.1:5173/api/*` → `http://127.0.0.1:8000/api/*`
- `ws://127.0.0.1:5173/ws/*` → `ws://127.0.0.1:8000/ws/*`

### How It Connects in Production (Cross-Origin / Cloud)
When the frontend and backend are hosted on different domains (e.g., Vercel + Render):

1. **Frontend (`frontend/.env.production` or Vercel Environment Variables):**
   ```env
   VITE_API_BASE_URL=https://your-backend-service.onrender.com
   ```
   - `frontend/src/services/apiClient.ts` prepends `VITE_API_BASE_URL` to all `/api/*` calls, video streams, thumbnails, event clips, and export URLs.
   - `frontend/src/hooks/useSessionProgressWs.ts` automatically converts `https://...` → `wss://...` (or `http://...` → `ws://...`) for live session progress WebSockets.

2. **Backend (`.env` or Render Environment Variables):**
   ```env
   CORS_ORIGINS=https://your-frontend.vercel.app,http://localhost:5173,http://127.0.0.1:5173
   ```
   - FastAPI's `CORSMiddleware` allows requests from every comma-separated origin listed in `CORS_ORIGINS`.

### Key API & WebSocket Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Backend liveness check |
| `GET` | `/api/models` | Loaded ONNX model status & classes |
| `POST` | `/api/videos/upload` | Chunked streaming video upload |
| `GET` | `/api/videos/{video_id}/stream` | HTTP 206 Range video streaming |
| `POST` | `/api/sessions` | Create analysis session with ROI & preset config |
| `POST` | `/api/sessions/{session_id}/start` | Start background AI analysis |
| `WS` | `/ws/sessions/{session_id}` | Real-time frame progress & status updates |
| `GET` | `/api/sessions/{session_id}/summary` | Aggregated bull, tamer, hold, foul & breed stats |
| `GET` | `/api/sessions/{session_id}/events` | Filterable valid/foul hold & safety events |
| `GET` | `/api/sessions/{session_id}/clips/{filename}` | Synchronized H.264 event clip playback |
| `GET` | `/api/sessions/{session_id}/winners` | Winner scoring & judge verification |
| `GET` | `/api/sessions/{session_id}/export/{csv\|xlsx\|json}` | Downloadable analytics reports |

---

## 6. Cloud Deployment (Vercel + Render)

### Backend on Render (`render.yaml` + `backend/Dockerfile`)
1. Push this repo to GitHub (with Git LFS enabled).
2. In Render, create a **Blueprint** or **Web Service** pointing to the repo using `backend/Dockerfile`.
3. Set environment variables:
   - `APP_ENV=production`
   - `CORS_ORIGINS=https://<your-vercel-app>.vercel.app`
   - `STORAGE_DIR=/app/storage` (attach a Persistent Disk if you want uploads/sessions preserved across restarts)

### Frontend on Vercel (`frontend/vercel.json`)
1. Import the GitHub repo in Vercel.
2. Set **Root Directory** to `frontend`.
3. Add Environment Variable:
   - `VITE_API_BASE_URL=https://<your-render-service>.onrender.com`
4. Deploy — `frontend/vercel.json` handles SPA routing automatically.

---

## 7. Hardware & Processor Requirements

| Tier | CPU (vCPU) | RAM | Disk | Expected Speed (15s Video) | Recommended For |
|---|---|---|---|---|---|
| **Minimum (Testing)** | 2 vCPU (x86_64 AVX2) | 4 GB | 5 GB | ~25–40s | Demos, short clips, Render Standard |
| **Recommended (Production)** | 4 vCPU (x86_64 AVX2) | 8 GB | 20+ GB SSD | ~12–18s | Live deployments, multiple concurrent uploads |
| **High-Throughput (Optional GPU)** | 8 vCPU + NVIDIA T4 / RTX GPU | 16 GB | 50+ GB SSD | ~3–5s | Multi-hour full-event video processing |

> **Note:** On Render, a **4 GB RAM** instance (Standard or higher) is recommended because ONNX Runtime loads YOLOv8, YOLOv8-Pose, RF-DETR Large, and DINOv2-Small into memory simultaneously (~1.5–2.2 GB peak RAM during inference).

---

## 8. Verification & Tests

### Backend Tests
```bash
.\.venv\Scripts\python.exe -m pytest backend/tests -v
```

### Frontend Production Build Check
```bash
cd frontend
npm run build
```
