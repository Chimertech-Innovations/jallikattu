"""Health, model status, custom model upload, system info, and storage routes."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import settings
from app.inference.model_manager import get_model_manager
from app.repositories.local_repository import get_repository
from app.schemas.models import HealthResponse, ModelsStatusResponse, SystemInfoResponse
from app.services.job_manager import get_job_manager
from app.services.system_service import collect_system_info
from app.utils.file_utils import ensure_within_directory, sanitize_filename

router = APIRouter(prefix="/api", tags=["System & Models"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(app_name=settings.APP_NAME)


@router.get("/models", response_model=ModelsStatusResponse)
def get_models_status(
    object_model: Optional[str] = None,
    pose_model: Optional[str] = None,
    anatomy_model: Optional[str] = None,
    foul_model: Optional[str] = None,
) -> ModelsStatusResponse:
    mm = get_model_manager()
    return mm.get_status(object_model, pose_model, anatomy_model, foul_model)


@router.post("/models/upload")
async def upload_custom_model(
    file: UploadFile = File(...),
    target_role: str = Form(default="custom"),
) -> dict:
    """Upload a custom .pt YOLO or .pth RF-DETR model (e.g. best.pt, rfdetr_large_v1.pth)."""
    if not file.filename or not file.filename.lower().endswith((".pt", ".pth")):
        raise HTTPException(status_code=400, detail="Only PyTorch .pt or .pth model files are supported.")

    safe_name = sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower() or ".pt"
    if target_role == "anatomy":
        dest_path = (
            settings.MODELS_DIR / "rfdetr_large_v1.pth"
            if ext == ".pth"
            else settings.ANATOMY_MODEL_PATH
        )
    elif target_role == "foul":
        dest_path = (
            settings.MODELS_DIR / "rfdetr_large_v1.pth"
            if ext == ".pth"
            else settings.FOUL_MODEL_PATH
        )
    else:
        dest_path = ensure_within_directory(
            settings.custom_models_dir, settings.custom_models_dir / safe_name
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(ext + ".tmp")
    total_bytes = 0
    try:
        with open(tmp_path, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                out.write(chunk)
        tmp_path.replace(dest_path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to save model file: {exc}") from exc

    mm = get_model_manager()
    # Clear cached model so it reloads with fresh metadata
    mm._loaded_models.clear()
    mm._load_errors.clear()

    info = mm.get_model_info(
        target_role if target_role in ("anatomy", "foul") else "object",
        dest_path.name,
    )
    return {
        "filename": dest_path.name,
        "path": str(dest_path),
        "size_bytes": total_bytes,
        "model_info": info.model_dump(),
    }


@router.get("/system/info", response_model=SystemInfoResponse)
def get_system_info() -> SystemInfoResponse:
    jm = get_job_manager()
    return collect_system_info(active_job_session_id=jm.active_session_id)


@router.get("/storage/stats")
def get_storage_stats() -> dict:
    def dir_size(p: Path) -> int:
        if not p.exists():
            return 0
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())

    repo = get_repository()
    return {
        "uploads_bytes": dir_size(settings.uploads_dir),
        "processed_bytes": dir_size(settings.processed_dir),
        "sessions_bytes": dir_size(settings.sessions_dir),
        "thumbnails_bytes": dir_size(settings.thumbnails_dir),
        "video_count": len(repo.list_videos()),
        "session_count": len(repo.list_sessions()),
        "disk_free_gb": round(shutil.disk_usage(str(settings.STORAGE_DIR)).free / (1024**3), 2),
    }
