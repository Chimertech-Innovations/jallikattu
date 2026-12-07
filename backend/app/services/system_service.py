"""Hardware, disk, CUDA, and FFmpeg environment diagnostics."""

from __future__ import annotations

import platform
import shutil
import sys
from typing import Optional

import psutil
import torch

from app.config import resolve_ffmpeg_executable, settings
from app.schemas.models import SystemInfoResponse


def collect_system_info(active_job_session_id: Optional[str] = None) -> SystemInfoResponse:
    mem = psutil.virtual_memory()
    disk = shutil.disk_usage(str(settings.STORAGE_DIR))
    cuda_avail = torch.cuda.is_available()
    gpu_name: Optional[str] = None
    gpu_mem: Optional[float] = None
    if cuda_avail:
        try:
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            gpu_mem = round(props.total_memory / (1024**3), 2)
        except Exception:
            pass

    ffmpeg_exe = resolve_ffmpeg_executable()

    return SystemInfoResponse(
        python_version=sys.version.split()[0],
        platform=f"{platform.system()} {platform.release()}",
        cpu_count=psutil.cpu_count(logical=True) or 1,
        cpu_info=platform.processor() or platform.machine(),
        ram_total_gb=round(mem.total / (1024**3), 2),
        ram_available_gb=round(mem.available / (1024**3), 2),
        disk_free_gb=round(disk.free / (1024**3), 2),
        cuda_available=cuda_avail,
        gpu_name=gpu_name,
        gpu_memory_gb=gpu_mem,
        ffmpeg_available=ffmpeg_exe is not None,
        ffmpeg_path=ffmpeg_exe,
        active_job_session_id=active_job_session_id,
    )
