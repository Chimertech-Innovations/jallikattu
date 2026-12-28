FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System dependencies for OpenCV, PyAV, and FFmpeg MP4 clip extraction
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Build with --build-arg USE_GPU=true for NVIDIA L4 / T4 CUDA deployment
ARG USE_GPU=false

# Install PyTorch (CPU by default; CUDA 12.1 when USE_GPU=true)
RUN pip install --upgrade pip && \
    if [ "$USE_GPU" = "true" ]; then \
        pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision; \
    else \
        pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision; \
    fi

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install -r /app/backend/requirements.txt && \
    if [ "$USE_GPU" = "true" ]; then \
        pip uninstall -y onnxruntime && pip install onnxruntime-gpu>=1.19.0; \
    fi

COPY backend /app/backend
# Copy lightweight model config/metadata if present (large >100MB ONNX/PTH weights can be downloaded via startup or mounted disk)
COPY models /app/models

WORKDIR /app/backend

ENV HOST=0.0.0.0 \
    PORT=8000 \
    STORAGE_DIR=/app/storage \
    MODELS_DIR=/app/models

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
