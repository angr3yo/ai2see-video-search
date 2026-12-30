"""Frame sampling. Timestamps come from the container, not from a guessed frame rate."""
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}


def list_videos(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise SystemExit(f"error: video folder not found: {folder}")
    vids = sorted(p for p in folder.iterdir()
                  if p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."))
    if not vids:
        raise SystemExit(f"error: no video files in {folder}")
    ids = [p.stem for p in vids]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise SystemExit(f"error: duplicate video IDs: {dupes}")
    return vids


def iter_frames(path):
    """Yield (time_s, retrieve) for every frame, reading the file once in order.

    grab() advances without converting the frame, so skipped frames stay cheap.
    Times are relative to the first frame of the supplied file.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first, prev, i = None, -1.0, 0
    try:
        while cap.grab():
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if first is None:
                first = t
            t -= first
            if t <= prev:  # container without usable timestamps
                t = prev + 1.0 / fps if i else 0.0
            prev = t
            i += 1
            yield t, cap.retrieve
    finally:
        cap.release()


def sample_frames(path, fps):
    """Yield (time_s, BGR frame): the first frame at or after each multiple of 1/fps."""
    step, k = 1.0 / fps, 0
    for t, retrieve in iter_frames(path):
        if t + 1e-6 >= k * step:
            ok, frame = retrieve()
            if ok:
                yield t, frame
                k = int((t + 1e-6) / step) + 1


def frame_at(path, time_s):
    """Return the frame closest to time_s, using the same clock as the index."""
    best, best_dt = None, float("inf")
    for t, retrieve in iter_frames(path):
        dt = abs(t - time_s)
        if dt < best_dt:
            best_dt = dt
            ok, frame = retrieve()
            if ok:
                best = frame
        elif t > time_s:
            break
    if best is None:
        raise IOError(f"no frame near {time_s}s in {path}")
    return best
