"""Video validation, metadata extraction, thumbnail generation, and sequential frame reading."""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional, Tuple

import cv2
import numpy as np

from app.utils.logging_utils import logger


SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@dataclass
class ExtractedVideoInfo:
    duration_seconds: float
    width: int
    height: int
    fps: float
    total_frames: int
    codec: str
    format_name: str


def _fourcc_to_str(fourcc_val: float) -> str:
    try:
        ival = int(fourcc_val)
        chars = [chr((ival >> (8 * i)) & 0xFF) for i in range(4)]
        cleaned = "".join(c if 32 <= ord(c) < 127 else "" for c in chars).strip()
        return cleaned or "unknown"
    except Exception:
        return "unknown"


def validate_and_extract_metadata(video_path: Path) -> ExtractedVideoInfo:
    """Validate that a file is a decodable video and extract metadata without loading into RAM."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    ext = video_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported video extension '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Video file could not be opened or uses an unsupported codec.")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        codec = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise ValueError("Video appears corrupted: failed to decode the initial frame.")

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]
    finally:
        cap.release()

    # Fallback / cross-check with PyAV if fps or total_frames is missing (common in WEBM/MKV)
    if fps <= 0.0 or total_frames <= 0:
        try:
            import av

            with av.open(str(video_path)) as container:
                vstream = next((s for s in container.streams if s.type == "video"), None)
                if vstream is not None:
                    if fps <= 0.0 and vstream.average_rate:
                        fps = float(vstream.average_rate)
                    if total_frames <= 0 and vstream.frames:
                        total_frames = int(vstream.frames)
                    if container.duration and fps > 0 and total_frames <= 0:
                        dur = float(container.duration) / 1_000_000.0
                        total_frames = max(1, int(round(dur * fps)))
        except Exception as exc:
            logger.warning("PyAV metadata fallback warning for %s: %s", video_path.name, exc)

    if fps <= 0.0:
        fps = 25.0

    # If still 0 total_frames (e.g. VFR webm), count frames sequentially safely only if needed,
    # or estimate via PyAV duration.
    if total_frames <= 0:
        cap2 = cv2.VideoCapture(str(video_path))
        count = 0
        try:
            while count < 500_000:
                ret, _ = cap2.read()
                if not ret:
                    break
                count += 1
        finally:
            cap2.release()
        total_frames = max(1, count)

    duration_seconds = round(float(total_frames) / float(fps), 3) if fps > 0 else 0.0

    return ExtractedVideoInfo(
        duration_seconds=duration_seconds,
        width=width,
        height=height,
        fps=round(fps, 3),
        total_frames=total_frames,
        codec=codec,
        format_name=ext.lstrip("."),
    )


def generate_video_thumbnail(
    video_path: Path, output_path: Path, target_frame: Optional[int] = None
) -> Path:
    """Extract a representative JPEG thumbnail from the video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video for thumbnail: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if target_frame is None:
            target_frame = min(max(0, total_frames // 10), 60)
        if target_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("Unable to decode frame for thumbnail.")

        h, w = frame.shape[:2]
        max_w = 640
        if w > max_w:
            scale = max_w / float(w)
            frame = cv2.resize(frame, (max_w, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return output_path
    finally:
        cap.release()


def iter_video_frames(
    video_path: Path | str,
    start_frame: int = 0,
    stride: int = 1,
    step_fn: Optional[Callable[[], int]] = None,
    fast_skip: bool = False,
) -> Iterator[Tuple[int, float, np.ndarray]]:
    """
    Stream frames sequentially from disk with bounded memory.
    When fast_skip=True and stride >= 3, uses a multi-threaded PyAV NONREF decoder
    running concurrently in a bounded queue so decoding overlaps CPU inference.
    Falls back cleanly to OpenCV cap.grab() when needed.
    """
    video_path = Path(video_path)
    step = max(1, int(stride))
    if fast_skip and start_frame == 0 and step >= 3:
        try:
            yield from _iter_pyav_threaded(video_path, step=step, step_fn=step_fn)
            return
        except Exception as exc:
            logger.debug("PyAV fast reader fallback to OpenCV for %s: %s", video_path.name, exc)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video stream: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 0.0:
        fps = 25.0

    try:
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        idx = start_frame
        next_emit_idx = start_frame
        while True:
            if idx < next_emit_idx:
                grabbed = cap.grab()
                if not grabbed:
                    break
                idx += 1
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ts = idx / fps
            yield idx, ts, frame
            cur_step = max(1, int(step_fn())) if step_fn is not None else step
            next_emit_idx = idx + cur_step
            idx += 1
    finally:
        cap.release()


def _iter_pyav_threaded(
    video_path: Path,
    step: int,
    step_fn: Optional[Callable[[], int]] = None,
) -> Iterator[Tuple[int, float, np.ndarray]]:
    """Decode only reference frames with PyAV AUTO threading on a producer thread."""
    import av

    q: "queue.Queue[Optional[Tuple[int, float, np.ndarray]]]" = queue.Queue(maxsize=2)
    stop_evt = threading.Event()
    err_holder: list[BaseException] = []

    # Probe stream availability before starting thread
    container = av.open(str(video_path))
    vstream = next((s for s in container.streams if s.type == "video"), None)
    if vstream is None:
        container.close()
        raise ValueError(f"No video stream in {video_path}")

    fps = float(vstream.average_rate or 25.0)
    if fps <= 0.0:
        fps = 25.0
    vstream.thread_type = "AUTO"
    try:
        vstream.codec_context.skip_frame = "NONREF"
    except Exception:
        pass

    def _producer() -> None:
        try:
            next_emit_ts = -1.0
            approx_idx = 0
            for frame in container.decode(vstream):
                if stop_evt.is_set():
                    break
                t_sec = (
                    float(frame.pts * frame.time_base)
                    if frame.pts is not None and frame.time_base is not None
                    else (approx_idx / fps)
                )
                approx_idx += 1
                if next_emit_ts < 0.0 or t_sec + (0.45 / fps) >= next_emit_ts:
                    bgr = frame.to_ndarray(format="bgr24")
                    f_idx = max(0, int(round(t_sec * fps)))
                    while not stop_evt.is_set():
                        try:
                            q.put((f_idx, t_sec, bgr), timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    cur_step = max(1, int(step_fn())) if step_fn is not None else step
                    next_emit_ts = t_sec + (float(cur_step) / fps)
        except BaseException as exc:
            err_holder.append(exc)
        finally:
            try:
                container.close()
            except Exception:
                pass
            while True:
                try:
                    q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if stop_evt.is_set():
                        break

    worker = threading.Thread(target=_producer, daemon=True, name=f"pyav-{video_path.stem[:12]}")
    worker.start()
    yielded = 0
    try:
        while True:
            item = q.get()
            if item is None:
                break
            yielded += 1
            yield item
        if err_holder and yielded == 0:
            raise err_holder[0]
    finally:
        stop_evt.set()
        worker.join(timeout=2.0)


def compute_frame_histogram(frame: np.ndarray) -> np.ndarray:
    """Compute normalized HSV histogram for fast shot-change detection."""
    small = (
        frame[::12, ::12]
        if frame.shape[0] >= 120 and frame.shape[1] >= 120
        else cv2.resize(frame, (160, 90), interpolation=cv2.INTER_NEAREST)
    )
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def is_shot_change(
    prev_hist: Optional[np.ndarray], curr_hist: np.ndarray, threshold: float = 0.15
) -> bool:
    """Return True when histogram correlation drops sharply, indicating a hard camera cut."""
    if prev_hist is None:
        return False
    corr = float(cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_CORREL))
    return corr < threshold
