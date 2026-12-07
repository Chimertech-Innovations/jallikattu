"""Video upload, metadata, thumbnail, streaming, and deletion routes."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from app.api.streaming import build_range_video_response
from app.config import settings
from app.repositories.local_repository import get_repository
from app.schemas.models import VideoMetadata
from app.utils.file_utils import ensure_within_directory, sanitize_filename
from app.utils.logging_utils import logger
from app.video.video_reader import (
    SUPPORTED_EXTENSIONS,
    generate_video_thumbnail,
    validate_and_extract_metadata,
)

router = APIRouter(prefix="/api/videos", tags=["Videos"])


@router.post("/upload", response_model=VideoMetadata)
async def upload_video(file: UploadFile = File(...)) -> VideoMetadata:
    """Stream an uploaded video directly to disk, validate decodability, extract metadata and thumbnail."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing video filename.")

    safe_orig = sanitize_filename(file.filename)
    ext = Path(safe_orig).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    # Check available disk space (require at least 200 MB free safety margin)
    disk_free = shutil.disk_usage(str(settings.uploads_dir)).free
    if disk_free < 200 * 1024 * 1024:
        raise HTTPException(
            status_code=507,
            detail="Insufficient disk space in storage directory for video upload.",
        )

    video_id = f"VID-{uuid.uuid4().hex[:10].upper()}"
    stored_filename = f"{video_id}_{safe_orig}"
    dest_path = ensure_within_directory(
        settings.uploads_dir, settings.uploads_dir / stored_filename
    )

    total_bytes = 0
    try:
        with open(dest_path, "wb") as out_fh:
            while True:
                chunk = await file.read(settings.UPLOAD_CHUNK_SIZE_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds maximum allowed size ({settings.MAX_UPLOAD_SIZE_BYTES} bytes).",
                    )
                out_fh.write(chunk)
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        logger.exception("Interrupted or failed upload for %s: %s", safe_orig, exc)
        raise HTTPException(status_code=500, detail=f"Video upload failed: {exc}") from exc

    if total_bytes == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        info = validate_and_extract_metadata(dest_path)
        thumb_path = ensure_within_directory(
            settings.thumbnails_dir, settings.thumbnails_dir / f"{video_id}.jpg"
        )
        generate_video_thumbnail(dest_path, thumb_path)
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        logger.warning("Video validation failed for %s: %s", safe_orig, exc)
        raise HTTPException(status_code=422, detail=f"Invalid or corrupted video: {exc}") from exc

    metadata = VideoMetadata(
        video_id=video_id,
        filename=stored_filename,
        original_filename=safe_orig,
        file_path=str(dest_path),
        thumbnail_path=str(thumb_path),
        file_size_bytes=total_bytes,
        duration_seconds=info.duration_seconds,
        width=info.width,
        height=info.height,
        fps=info.fps,
        total_frames=info.total_frames,
        codec=info.codec,
        format_name=info.format_name,
    )
    repo = get_repository()
    repo.save_video(metadata)
    logger.info("Uploaded video %s (%s, %.1fs)", video_id, safe_orig, info.duration_seconds)
    return metadata


@router.get("", response_model=List[VideoMetadata])
def list_videos() -> List[VideoMetadata]:
    return get_repository().list_videos()


@router.get("/{video_id}", response_model=VideoMetadata)
def get_video(video_id: str) -> VideoMetadata:
    video = get_repository().get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
    return video


@router.delete("/{video_id}")
def delete_video(video_id: str) -> dict:
    repo = get_repository()
    ok = repo.delete_video(video_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
    return {"deleted": True, "video_id": video_id}


@router.get("/{video_id}/thumbnail")
def get_video_thumbnail(video_id: str) -> FileResponse:
    video = get_repository().get_video(video_id)
    if not video or not video.thumbnail_path:
        raise HTTPException(status_code=404, detail="Thumbnail not found.")
    tpath = Path(video.thumbnail_path)
    if not tpath.exists():
        raise HTTPException(status_code=404, detail="Thumbnail file missing on disk.")
    return FileResponse(str(tpath), media_type="image/jpeg")


@router.get("/{video_id}/stream")
def stream_video(video_id: str, request: Request):
    video = get_repository().get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
    fpath = ensure_within_directory(settings.uploads_dir, Path(video.file_path))
    return build_range_video_response(fpath, request)
