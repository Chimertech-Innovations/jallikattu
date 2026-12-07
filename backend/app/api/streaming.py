"""HTTP 206 Range streaming helper for large video files."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Iterator, Optional

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse


def _iter_file_range(path: Path, start: int, end: int, chunk_size: int = 1024 * 1024) -> Iterator[bytes]:
    remaining = end - start + 1
    with open(path, "rb") as fh:
        fh.seek(start)
        while remaining > 0:
            to_read = min(chunk_size, remaining)
            chunk = fh.read(to_read)
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def build_range_video_response(
    file_path: Path, request: Request, fallback_media_type: str = "video/mp4"
) -> StreamingResponse:
    """Return a StreamingResponse supporting HTTP Range requests (206 Partial Content)."""
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Video file not found.")

    file_size = file_path.stat().st_size
    if file_size == 0:
        raise HTTPException(status_code=404, detail="Video file is empty.")

    media_type, _ = mimetypes.guess_type(str(file_path))
    content_type = media_type or fallback_media_type

    range_header: Optional[str] = request.headers.get("range")
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Disposition": f'inline; filename="{file_path.name}"',
    }

    if range_header:
        # Format: bytes=start-end
        try:
            units, _, spec = range_header.partition("=")
            if units.strip().lower() != "bytes":
                raise ValueError("Unsupported range unit")
            start_str, _, end_str = spec.strip().partition("-")
            if start_str == "":
                # Suffix byte range: -N
                suffix_len = int(end_str)
                start = max(0, file_size - suffix_len)
                end = file_size - 1
            else:
                start = int(start_str)
                end = int(end_str) if end_str else file_size - 1
            if start < 0 or end >= file_size or start > end:
                raise HTTPException(
                    status_code=416,
                    detail="Requested Range Not Satisfiable",
                    headers={"Content-Range": f"bytes */{file_size}"},
                )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=416, detail=f"Invalid Range header: {exc}") from exc

        content_length = end - start + 1
        headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"
        headers["Content-Length"] = str(content_length)
        return StreamingResponse(
            _iter_file_range(file_path, start, end),
            status_code=206,
            media_type=content_type,
            headers=headers,
        )

    headers["Content-Length"] = str(file_size)
    return StreamingResponse(
        _iter_file_range(file_path, 0, file_size - 1),
        status_code=200,
        media_type=content_type,
        headers=headers,
    )
