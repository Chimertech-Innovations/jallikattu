"""Centralized configuration for Jallikattu AI backend."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_ffmpeg_executable() -> str | None:
    """Find ffmpeg on PATH or fall back to imageio-ffmpeg bundled binary."""
    path_bin = shutil.which("ffmpeg")
    if path_bin:
        return path_bin
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return None


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Jallikattu AI"
    APP_ENV: str = "development"
    HOST: str = "127.0.0.1"
    PORT: int = 8000

    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    STORAGE_DIR: Path = PROJECT_ROOT / "storage"
    MODELS_DIR: Path = PROJECT_ROOT / "models"

    MAX_UPLOAD_SIZE_BYTES: int = 10 * 1024 * 1024 * 1024  # 10 GB
    UPLOAD_CHUNK_SIZE_BYTES: int = 4 * 1024 * 1024  # 4 MB

    OBJECT_MODEL_PATH: Path = PROJECT_ROOT / "models" / "yolov8n.pt"
    POSE_MODEL_PATH: Path = PROJECT_ROOT / "models" / "yolov8n-pose.pt"
    RTMPOSE_MODEL_DIR: Path = PROJECT_ROOT / "models" / "rtmpose_handover"
    ANATOMY_MODEL_PATH: Path = PROJECT_ROOT / "models" / "best.pt"
    RFDETR_V2D_DIR: Path = PROJECT_ROOT / "models" / "rfdetr_v2d"
    FOUL_MODEL_PATH: Path = PROJECT_ROOT / "models" / "foul_model.pt"
    BREED_MODEL_DIR: Path = PROJECT_ROOT / "models" / "breed_classifier"
    DEPTH_MODEL_DIR: Path = PROJECT_ROOT / "models" / "depth_anything_v2"
    GRIP_MODEL_DIR: Path = PROJECT_ROOT / "models" / "grip_classifier"

    # Final combined prediction threshold & auto-publish client settings
    AUTO_PUBLISH_MIN_CONF: float = 0.60
    AUTO_PUBLISH_REVIEW_MIN_CONF: float = 0.40
    PUBLISH_ENDPOINT_URL: str = ""
    PUBLISH_API_KEY: str = ""
    PUBLISH_AUTH_HEADER: str = "Authorization"
    PUBLISH_TIMEOUT_SECONDS: float = 20.0
    PUBLISH_MAX_RETRIES: int = 3

    DEFAULT_DEVICE: Literal["auto", "cpu", "cuda"] = "auto"
    DEFAULT_TRACKER: Literal["bytetrack", "botsort"] = "bytetrack"
    DEFAULT_OBJECT_CONF: float = 0.35
    DEFAULT_POSE_CONF: float = 0.35
    DEFAULT_ANATOMY_CONF: float = 0.30
    DEFAULT_INFERENCE_FPS: float = 2.0
    DEFAULT_PROCESSING_RESOLUTION: int = 416
    CHECKPOINT_INTERVAL_FRAMES: int = 150
    SAVE_FRAME_DETECTIONS: bool = False

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def uploads_dir(self) -> Path:
        return self.STORAGE_DIR / "uploads"

    @property
    def processed_dir(self) -> Path:
        return self.STORAGE_DIR / "processed"

    @property
    def thumbnails_dir(self) -> Path:
        return self.STORAGE_DIR / "thumbnails"

    @property
    def sessions_dir(self) -> Path:
        return self.STORAGE_DIR / "sessions"

    @property
    def reports_dir(self) -> Path:
        return self.STORAGE_DIR / "reports"

    @property
    def logs_dir(self) -> Path:
        return self.STORAGE_DIR / "logs"

    @property
    def tmp_dir(self) -> Path:
        return self.STORAGE_DIR / "tmp"

    @property
    def custom_models_dir(self) -> Path:
        return self.MODELS_DIR / "custom"

    def ensure_directories(self) -> None:
        """Create required storage and model directories and route temp files to STORAGE_DIR/tmp."""
        for directory in (
            self.STORAGE_DIR,
            self.uploads_dir,
            self.processed_dir,
            self.thumbnails_dir,
            self.sessions_dir,
            self.reports_dir,
            self.logs_dir,
            self.tmp_dir,
            self.MODELS_DIR,
            self.custom_models_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        tmp_str = str(self.tmp_dir.resolve())
        os.environ["TMP"] = tmp_str
        os.environ["TEMP"] = tmp_str
        os.environ["TMPDIR"] = tmp_str
        tempfile.tempdir = tmp_str


settings = Settings()
settings.ensure_directories()
