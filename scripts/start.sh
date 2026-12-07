#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

[ ! -f ".env" ] && [ -f ".env.example" ] && cp .env.example .env

PY_CMD="python3"
[ -x "backend/.venv/bin/python" ] && PY_CMD="$(pwd)/backend/.venv/bin/python"

echo "Starting Backend on http://127.0.0.1:8000 ..."
(cd backend && PYTHONPATH="$(pwd)" "$PY_CMD" -m uvicorn app.main:app --host 127.0.0.1 --port 8000) &
BACK_PID=$!

echo "Starting Frontend on http://localhost:5173 ..."
(cd frontend && npm run dev) &
FRONT_PID=$!

trap 'kill "$BACK_PID" "$FRONT_PID" 2>/dev/null || true' EXIT INT TERM
wait
