#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== Jallikattu AI - Linux/macOS Setup ==="

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 not found."
  exit 1
fi
python3 --version

if [ ! -d "backend/.venv" ]; then
  python3 -m venv backend/.venv
fi

source backend/.venv/bin/activate
pip install --upgrade pip
pip install -r backend/requirements.txt

if ! command -v node >/dev/null 2>&1; then
  echo "[ERROR] node not found."
  exit 1
fi
node --version

(cd frontend && npm install)

if command -v ffmpeg >/dev/null 2>&1; then
  echo "[OK] System ffmpeg detected."
else
  python3 -c "import imageio_ffmpeg; print('[OK] Bundled FFmpeg:', imageio_ffmpeg.get_ffmpeg_exe())" || echo "[WARN] ffmpeg missing."
fi

mkdir -p storage/uploads storage/processed storage/thumbnails storage/sessions storage/reports storage/logs models/custom

if [ ! -f "models/yolov8n.pt" ]; then
  python3 -c "from ultralytics import YOLO; import shutil; YOLO('yolov8n.pt'); shutil.move('yolov8n.pt', 'models/yolov8n.pt')"
fi
if [ ! -f "models/yolov8n-pose.pt" ]; then
  python3 -c "from ultralytics import YOLO; import shutil; YOLO('yolov8n-pose.pt'); shutil.move('yolov8n-pose.pt', 'models/yolov8n-pose.pt')"
fi

echo "Setup complete! Run ./scripts/start.sh to start the application."
