# Jallikattu AI — Intelligent Event Video Analytics Platform

Full-stack AI video analytics platform for **Jallikattu** events built with **FastAPI**, **ONNX Runtime (CUDA GPU / CPU)**, **YOLOv8n**, **RTMDet-Nano + RTMPose-M**, **RF-DETR Large V2D**, **DINOv2-Small**, **Depth Anything V2 Small**, **ByteTrack / BoT-SORT**, **OpenCV / FFmpeg**, and **React + TypeScript + Tailwind CSS**.

The platform automatically detects bulls, tamers, valid hump holds, invalid/foul holds (horn, tail, hind legs), and native cattle breeds, filters 2D camera-angle false fouls using 3D depth estimation, extracts browser-ready **10–15s H.264 highlight clips**, and evaluates events against a configurable **auto-publish confidence threshold**.

---

## Table of Contents

1. [Pipeline Architecture](#1-pipeline-architecture)
2. [Required AI Models & Folder Layout](#2-required-ai-models--folder-layout)
3. [Quick Setup — Local (Windows / Linux CPU)](#3-quick-setup--local-windows--linux-cpu)
4. [Quick Setup — NVIDIA L4 / T4 GPU (JarvisLabs / Ubuntu)](#4-quick-setup--nvidia-l4--t4-gpu-jarvislabs--ubuntu)
5. [Docker Build (CPU & L4 GPU)](#5-docker-build-cpu--l4-gpu)
6. [Configuration & Auto-Publish Threshold (`.env`)](#6-configuration--auto-publish-threshold-env)
7. [API Endpoints & Output Artifacts](#7-api-endpoints--output-artifacts)
8. [Hardware & Memory Requirements](#8-hardware--memory-requirements)
9. [Running Tests](#9-running-tests)

---

## 1. Pipeline Architecture

```text
Video Upload (any FPS / resolution / duration)
  │
  ├─► 1. YOLOv8n (416px ONNX)             ──► Bull & initial person proposals
  ├─► 2. RTMDet-Nano + RTMPose-M ONNX     ──► Tamer boxes + 17 keypoints (wrists)
  ├─► 3. RF-DETR Large V2D (896px ONNX)   ──► Bull parts: hump, horn, tail, hind_legs
  │      └─ Rear-view fallback: reconstructs bull bbox from parts if YOLOv8n drops it
  ├─► 4. ByteTrack + Re-ID                ──► Persistent B-0001.. & T-0001.. IDs
  ├─► 5. DINOv2-Small ONNX                ──► 5-class native cattle breed
  ├─► 6. InteractionAnalyzer + Depth V2   ──► Valid hump hold vs. Horn/Tail/Leg fouls
  │      └─ 3D depth gate (depth_diff <= 0.24) + wrist-to-part motion-lock
  └─► 7. FFmpeg 10–15s Clip Cutter + HighlightPublisher
         └─ Cuts H.264 +faststart clips & writes reports/publish_report.json
```

### Combined Prediction Confidence & Decision Tiers
- **Anatomical contact (`bull_hump`, `bull_horn`, `bull_tail`, `bull_hind_legs`):**
  `frame_conf = (wrist_conf + rfdetr_anatomy_conf + tamer_conf) / 3`
- **General body contact:**
  `frame_conf = (wrist_conf + bull_conf + tamer_conf) / 3`
- **Final event confidence:** Mean of `frame_conf` across all consecutive frames of the event.
- **Auto-publish decision (`backend/app/services/highlight_publisher.py`):**
  - `confidence >= AUTO_PUBLISH_MIN_CONF` (default `0.60`) → `auto_publish`
  - `AUTO_PUBLISH_REVIEW_MIN_CONF <= confidence < AUTO_PUBLISH_MIN_CONF` (default `0.40–0.59`) → `manual_review`
  - `confidence < AUTO_PUBLISH_REVIEW_MIN_CONF` (`< 0.40`) → `ignore`

---

## 2. Required AI Models & Folder Layout

Large `.onnx` / `.pt` handover bundles are excluded in `.gitignore`. Place the 5 active model sets under `models/` with this exact directory structure:

```text
models/
├── yolov8n.pt                                        # Bull & person detector (fallback)
├── yolov8n_416.onnx                                  # Fast ONNX bull & person detector
├── rtmpose_handover/                                 # From RTMPose_ONNX_Handover.zip
│   └── models/
│       ├── rtmdet_nano_person.onnx                   # Person detector (~4 MB)
│       └── rtmpose_m.onnx                            # 17-keypoint pose model (~54 MB)
├── rfdetr_v2d/                                       # From v2d_onnx_handover_*.zip
│   ├── rfdetr-large.onnx                             # Bull anatomy 896x896 (~130 MB)
│   └── class_thresholds.json                         # hump: 0.675, horn: 0.40, tail: 0.65, legs: 0.65
├── breed_classifier/                                 # Tracked in repo
│   ├── config/class_mapping.json                     # Other, Bargur, Kangayam, Pulikulam, Umblachery
│   └── models/
│       ├── dinov2_encoder.onnx
│       └── breed_classifier.onnx
└── depth_anything_v2/                                # Public pretrained ONNX (~99 MB)
    └── depth_anything_v2_small.onnx
```

### Download Depth Anything V2 Small ONNX
```bash
mkdir -p models/depth_anything_v2
wget -O models/depth_anything_v2/depth_anything_v2_small.onnx \
  https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx
```

*(Note: `models/grip_classifier/` is an optional post-Jan 8 hook and is **not required** — the pipeline skips it automatically when absent.)*

---

## 3. Quick Setup — Local (Windows / Linux CPU)

### Prerequisites
- **Python 3.11+**
- **Node.js 18+** & **npm**
- **FFmpeg** (on `PATH`, or auto-resolved via `imageio-ffmpeg`)

### 1. Backend
```bash
git clone https://github.com/Chimertech-Innovations/jallikattu.git
cd jallikattu

# Create & activate virtual environment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install --upgrade pip
pip install -r backend/requirements.txt

# Copy env template (optional)
cp .env.example .env

# Start FastAPI backend on :8000
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```
Open **http://127.0.0.1:5173** in your browser. Vite proxies `/api/*` and `/ws/*` to `http://127.0.0.1:8000`.

---

## 4. Quick Setup — NVIDIA L4 / T4 GPU (JarvisLabs / Ubuntu)

All 5 ONNX adapters use `backend/app/inference/onnx_runner.py` (`prefer_gpu=True`) and automatically bind **`CUDAExecutionProvider`** when CUDA 12.x + cuDNN 9 + `onnxruntime-gpu` are installed.

```bash
git clone https://github.com/Chimertech-Innovations/jallikattu.git
cd jallikattu

# 1. System libraries
apt-get update && apt-get install -y ffmpeg libgl1 libglib2.0-0

# 2. Install CUDA 12.1 PyTorch + backend dependencies
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision
pip install -r backend/requirements.txt

# 3. Replace CPU onnxruntime with onnxruntime-gpu (important: avoid collision)
pip uninstall -y onnxruntime
pip install "onnxruntime-gpu>=1.19.0"

# 4. Place models under ./models/ (see Section 2)

# 5. Configure GPU mode & auto-publish thresholds
cat << 'EOF' > .env
DEFAULT_DEVICE=cuda
AUTO_PUBLISH_MIN_CONF=0.60
AUTO_PUBLISH_REVIEW_MIN_CONF=0.40
PUBLISH_ENDPOINT_URL=
PUBLISH_API_KEY=
EOF

# 6. Verify CUDAExecutionProvider is active
python -c "import onnxruntime as ort; print(ort.get_available_providers())"

# 7. Launch API server
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## 5. Docker Build (CPU & L4 GPU)

```bash
# CPU image (default)
docker build -f backend/Dockerfile -t jallikattu-backend:cpu .
docker run -p 8000:8000 -v $(pwd)/models:/app/models jallikattu-backend:cpu

# NVIDIA L4 / T4 GPU image
docker build --build-arg USE_GPU=true -f backend/Dockerfile -t jallikattu-backend:gpu .
docker run --gpus all -p 8000:8000 -v $(pwd)/models:/app/models -e DEFAULT_DEVICE=cuda jallikattu-backend:gpu
```

---

## 6. Configuration & Auto-Publish Threshold (`.env`)

| Variable | Default | Description |
|---|---|---|
| `DEFAULT_DEVICE` | `auto` | `cuda`, `cpu`, or `auto` |
| `AUTO_PUBLISH_MIN_CONF` | `0.60` | Minimum combined confidence for `auto_publish` |
| `AUTO_PUBLISH_REVIEW_MIN_CONF` | `0.40` | Minimum confidence for `manual_review` (below → `ignore`) |
| `PUBLISH_ENDPOINT_URL` | `""` | Target webhook/API URL (leave empty for `dry_run` mode) |
| `PUBLISH_API_KEY` | `""` | Bearer token or API key for auto-publish requests |
| `PUBLISH_AUTH_HEADER` | `Authorization` | Header name (`Authorization` or `X-API-Key`) |
| `PUBLISH_MAX_RETRIES` | `3` | Retry attempts with exponential backoff |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins |

---

## 7. API Endpoints & Output Artifacts

### Core REST & WebSocket Endpoints
- `GET /api/health` — Server health & active models
- `POST /api/videos/upload` — Upload a Jallikattu video (`.mp4`, `.mov`, `.webm`, `.mkv`)
- `POST /api/sessions` — Start an analysis session for an uploaded `video_id`
- `WS /ws/sessions/{session_id}` — Live progress, FPS, and ETA updates
- `GET /api/sessions/{session_id}` — Session metadata, summary & performance telemetry
- `GET /api/sessions/{session_id}/events` — Detected interactions & fouls (`?foul_only=true`)
- `GET /api/sessions/{session_id}/bulls` — Tracked bulls & predicted breeds
- `GET /api/sessions/{session_id}/winners` — Winner scoring & verification

### Session Output Directory (`storage/sessions/<session_id>/`)
- `metadata.json` — Full summary + per-model latency & quality telemetry
- `interactions.jsonl` — Every detected contact/foul event with timestamps & confidence
- `clips/` — 10–15s browser-playable H.264 `.mp4` highlight clips
- `screenshots/` — Annotated bull, tamer, and event crops
- `reports/publish_report.json` — Auto-publish vs. manual-review decision breakdown

---

## 8. Hardware & Memory Requirements

| Resource | Minimum (CPU Only) | Recommended (NVIDIA L4 / T4 GPU) |
|---|---|---|
| **Compute** | 4 vCPU (x86_64 AVX2) | 4 vCPU + 1× NVIDIA T4 (16 GB) or L4 (24 GB) |
| **RAM / VRAM** | 8 GB RAM (~4.5 GB peak) | 16 GB RAM + 16–24 GB VRAM (~4.5 GB peak) |
| **Disk** | 25 GB SSD | 30–50 GB SSD |
| **15s Video Runtime** | ~1.5 – 3.5 min | **~6 – 10 seconds** |

---

## 9. Running Tests

```bash
cd backend
pytest -q
```
