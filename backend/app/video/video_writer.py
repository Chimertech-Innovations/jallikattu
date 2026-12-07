"""Browser-compatible MP4 video writer using FFmpeg H.264 pipe with OpenCV fallback."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.config import resolve_ffmpeg_executable
from app.utils.logging_utils import logger


class AnnotatedVideoWriter:
    """Writes BGR frames sequentially to an MP4 file playable in modern web browsers."""

    def __init__(self, output_path: Path, width: int, height: int, fps: float) -> None:
        self.output_path = output_path
        self.width = width - (width % 2)  # H.264 requires even dimensions
        self.height = height - (height % 2)
        self.fps = max(1.0, float(fps))
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        self._ffmpeg_proc: Optional[subprocess.Popen] = None
        self._cv_writer: Optional[cv2.VideoWriter] = None
        self._closed = False

        ffmpeg_exe = resolve_ffmpeg_executable()
        if ffmpeg_exe:
            cmd = [
                ffmpeg_exe,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                f"{self.fps:.3f}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "25",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ]
            try:
                self._ffmpeg_proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                logger.info("AnnotatedVideoWriter using FFmpeg H.264 encoder: %s", self.output_path)
            except Exception as exc:
                logger.warning("Failed to launch FFmpeg writer, falling back to OpenCV: %s", exc)
                self._ffmpeg_proc = None

        if self._ffmpeg_proc is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(
                str(self.output_path), fourcc, self.fps, (self.width, self.height)
            )
            logger.info("AnnotatedVideoWriter using OpenCV fallback: %s", self.output_path)

    def write(self, frame: np.ndarray) -> None:
        if self._closed:
            return
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        if self._ffmpeg_proc is not None and self._ffmpeg_proc.stdin is not None:
            try:
                self._ffmpeg_proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            except BrokenPipeError:
                err = ""
                if self._ffmpeg_proc.stderr:
                    err = self._ffmpeg_proc.stderr.read().decode("utf-8", errors="ignore")
                logger.error("FFmpeg pipe broken while writing %s: %s", self.output_path, err)
                self._ffmpeg_proc = None
        elif self._cv_writer is not None:
            self._cv_writer.write(frame)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ffmpeg_proc is not None:
            try:
                if self._ffmpeg_proc.stdin:
                    self._ffmpeg_proc.stdin.close()
                self._ffmpeg_proc.wait(timeout=60)
            except Exception as exc:
                logger.warning("Error closing FFmpeg writer: %s", exc)
                try:
                    self._ffmpeg_proc.kill()
                except Exception:
                    pass
        if self._cv_writer is not None:
            self._cv_writer.release()

    def __enter__(self) -> "AnnotatedVideoWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
