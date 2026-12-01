"""Video reading/writing and the per-video cache for model passes.

Frame indices everywhere in the pipeline count *processed* frames. A video faster than
``video.max_fps`` (a 59.94 fps broadcast) is processed at every ``stride``-th frame, so frame t is
raw frame t * stride and the effective frame rate is fps / stride; every reader here takes the
stride so all stages agree on what frame t is.
"""
from __future__ import annotations

import hashlib
import logging
import os
import pickle
import shutil
import subprocess
import tempfile
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)


def frame_stride(fps: float, max_fps: Optional[float]) -> int:
    """Every how many frames to process: 1 up to max_fps, 2 for 59.94 against 30 (0/None: every frame)."""
    if not max_fps or not fps or fps <= 0:
        return 1
    return max(1, int(fps / max_fps + 0.1))


def video_info(path: str | Path, stride: int = 1) -> tuple[float, int, tuple[int, int]]:
    """(fps, frame count, (width, height)) as processed at this stride."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return fps / stride, -(-n // stride), size


def iter_frames(path: str | Path, stride: int = 1, start: int = 0) -> Iterator[np.ndarray]:
    """BGR frames one at a time, so a full game never sits in memory: every stride-th frame,
    from processed frame `start` on (the frames before it are decoded but not converted)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        for _ in range(start * stride):   # stepping is exact; seeking in an mp4 can land a frame off
            if not cap.grab():
                return
        i = 0
        while True:
            if i % stride:
                ok = cap.grab()
            else:
                ok, frame = cap.read()
                if ok:
                    yield frame
            if not ok:
                break
            i += 1
    finally:
        cap.release()


def iter_frames_at(path: str | Path, wanted, stride: int = 1) -> Iterator[tuple[int, np.ndarray]]:
    """(frame index, frame) for the wanted (processed) indices, in one sequential pass, one frame
    in memory at a time (a long clip's sampled frames would not all fit)."""
    want = set(int(w) * stride for w in wanted)
    if not want:
        return
    last = max(want)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    try:
        for i in range(last + 1):
            if i in want:          # decode and convert only the frames wanted; the rest are just stepped over
                ok, frame = cap.read()
                if not ok:
                    break
                yield i // stride, frame
            elif not cap.grab():
                break
    finally:
        cap.release()


def read_frames_at(path: str | Path, wanted: list[int], stride: int = 1) -> dict[int, np.ndarray]:
    """{frame index: frame} for a sorted list of indices, in one sequential pass."""
    return dict(iter_frames_at(path, wanted, stride))


def ffmpeg_exe() -> Optional[str]:
    """An ffmpeg binary: on the PATH (Colab has one), else the one pip's imageio-ffmpeg ships."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - not installed: fall back to OpenCV's writer
        return None


class VideoWriter:
    """H.264 mp4 through ffmpeg (plays in browsers, about a tenth of OpenCV's mp4v size: a 2-hour
    720p game is ~1-2 GB instead of 10+), or OpenCV's mp4v when no ffmpeg is found. Written to
    local disk and moved into place at the end, so a Drive folder never holds half a video."""

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int], crf: int = 26):
        self.path, self.fps, self.size = Path(path), fps, size
        fd, tmp = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        self.tmp = Path(tmp)
        exe = ffmpeg_exe()
        self.proc = self.cv = None
        if exe:
            w, h = size
            self.proc = subprocess.Popen(
                [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                 "-r", f"{fps:.5f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.tmp)],
                stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame: np.ndarray) -> None:
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self.cv.write(frame)

    def release(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {self.path}")
        else:
            self.cv.release()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(self.tmp), str(self.path))

    def abort(self) -> None:
        if self.proc is not None:
            self.proc.kill()
        elif self.cv is not None:
            self.cv.release()
        self.tmp.unlink(missing_ok=True)


def save_video(frames, path: str | Path, fps: float) -> None:
    frames = iter(frames)
    first = next(frames)
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    writer.write(first)
    for f in frames:
        writer.write(f)
    writer.release()


def _cache_path(cache_dir: str | Path, video: str | Path, stage: str, settings: Any) -> Path:
    p = Path(video)
    digest = hashlib.md5(f"{p.name}|{p.stat().st_size}|{stage}|{settings!r}".encode()).hexdigest()[:10]
    return Path(cache_dir) / f"{p.stem}_{stage}_{digest}.pkl"


def _load(path: Path):
    """The pickle at path, or None if it is missing or cut short (a disconnect while writing)."""
    if not path.exists():
        return None
    try:
        with open(path, "rb") as fh:
            return (pickle.load(fh),)
    except (EOFError, pickle.UnpicklingError, OSError, ValueError, AttributeError, ImportError) as e:
        log.warning("cache file %s is unreadable (%s); recomputing it", path.name, e)
        return None


def _save(path: Path, value: Any) -> None:
    """Write to a temporary name, then rename: a file under the final name is always complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def cached(cache_dir: str | Path | None, video: str | Path, stage: str, settings: Any,
           compute: Callable[[], Any]) -> Any:
    """Run compute() once per (video, stage, settings) and keep the result as a pickle.

    The key includes the video's name and size and a hash of the settings, so changing a model
    or a threshold recomputes that stage only. Delete the cache folder to force a full rerun.
    """
    if cache_dir is None:
        return compute()
    path = _cache_path(cache_dir, video, stage, settings)
    hit = _load(path)
    if hit is not None:
        return hit[0]
    value = compute()
    _save(path, value)
    return value


def cached_chunks(cache_dir: str | Path | None, video: str | Path, stage: str, settings: Any,
                  run_chunk: Callable[[int, int, Any], tuple[Any, int]], combine: Callable[[list], Any],
                  chunk: int, total: Optional[int] = None) -> Any:
    """Like ``cached``, for a pass over the frames of a long video that can be stopped and picked
    up again (a Colab disconnect two hours into a full game).

    run_chunk(start, count, previous part) does processed frames start..start+count-1 and returns
    (part, frames done); fewer than count done means the video ended. Each part is saved as soon
    as it is done; a rerun skips the parts already saved. When the last one is done, combine(parts)
    is saved under the same name ``cached`` uses (so a finished stage is one file) and the parts
    are deleted."""
    if cache_dir is None or not chunk:
        parts, start, prev = [], 0, None
        while True:
            part, done = run_chunk(start, chunk or 10 ** 12, prev)
            parts.append(part)
            prev, start = part, start + done
            if not chunk or done < chunk:
                return combine(parts)
    path = _cache_path(cache_dir, video, stage, settings)
    hit = _load(path)
    if hit is not None:
        return hit[0]
    parts, k, prev = [], 0, None
    n_parts = -(-total // chunk) if total else None
    while True:
        pp = path.with_name(f"{path.stem}_part{k:04d}.pkl")
        hit = _load(pp)
        if hit is not None:
            part, done = hit[0]
            log.info("%s: part %d%s already done", stage, k + 1, f"/{n_parts}" if n_parts else "")
        else:
            log.info("%s: part %d%s (frames %d-%d)", stage, k + 1, f"/{n_parts}" if n_parts else "",
                     k * chunk, (k + 1) * chunk - 1)
            part, done = run_chunk(k * chunk, chunk, prev)
            _save(pp, (part, done))
        parts.append(part)
        prev = part
        if done < chunk:
            break
        k += 1
    value = combine(parts)
    _save(path, value)
    for j in range(k + 1):
        path.with_name(f"{path.stem}_part{j:04d}.pkl").unlink(missing_ok=True)
    return value


def take(frames: Iterator[np.ndarray], count: int, counter: list) -> Iterator[np.ndarray]:
    """At most count frames, counting them into counter[0]."""
    for f in islice(frames, count):
        counter[0] += 1
        yield f
