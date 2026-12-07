"""Hugging Face Spaces entry point for Jallikattu AI FastAPI backend.

Mounts a lightweight Gradio status page at `/` while serving all FastAPI
REST (`/api/*`), WebSocket (`/ws/*`), and Swagger (`/docs`) endpoints on port 7860.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"

# Ensure backend `app.*` imports resolve cleanly when launched from repo root
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Use writable temp storage on Hugging Face Spaces unless overridden via Space Variables
os.environ.setdefault("STORAGE_DIR", "/tmp/jallikattu_storage")
os.environ.setdefault("MODELS_DIR", str(ROOT_DIR / "models"))
os.environ.setdefault("APP_ENV", "production")

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402
from app.main import app as fastapi_app  # noqa: E402

with gr.Blocks(title="Jallikattu AI Backend") as status_ui:
    gr.Markdown(
        """
        # Jallikattu AI — Backend API Running

        This Hugging Face Space hosts the **FastAPI + ONNX Runtime** backend for **Jallikattu AI**.

        - **Health Check:** `/api/health`
        - **Loaded ONNX Models:** `/api/models`
        - **Interactive API Docs (Swagger):** `/docs`
        - **WebSocket Progress:** `/ws/sessions/{session_id}`

        Connect your Vercel frontend by setting:
        ```env
        VITE_API_BASE_URL=https://silambusam-jallikattu.hf.space
        ```
        """
    )

# Mount Gradio at `/` after FastAPI routes so `/api/*`, `/ws/*`, and `/docs` stay active
app = gr.mount_gradio_app(fastapi_app, status_ui, path="/")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
