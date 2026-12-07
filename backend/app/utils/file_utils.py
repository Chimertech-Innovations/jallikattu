"""File sanitization, safe path resolution, and atomic write helpers."""

from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any


SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Sanitize a user-supplied filename to prevent path traversal and invalid chars."""
    base = Path(filename or "video.mp4").name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = f"upload_{uuid.uuid4().hex[:8]}"
    return cleaned[:180]


def ensure_within_directory(base_dir: Path, target_path: Path) -> Path:
    """Ensure target_path resolves strictly inside base_dir."""
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError(f"Path traversal blocked: {target_path}") from exc
    return resolved_target


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write text to path via temporary file + os.replace (with Windows retry)."""
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(6):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.025)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write JSON data to path."""
    atomic_write_text(path, json.dumps(data, indent=2, default=str))


def append_jsonl(path: Path, record: Any) -> None:
    """Append a single JSON record as a line to a .jsonl file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, default=str) + "\n"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
