"""Build, save and load the index.

Every sampled frame has one row in crop_id. Each entry points at a vector, and unchanged crops
point at the vector already computed for an earlier frame. Column 0 is the whole frame.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .crops import DEFAULT_SIZES, ChangeDetector, grid
from .model import fit_frame
from .video import list_videos, sample_frames

DEFAULT_REUSE = 12
JPEG_QUALITY = 90


def embed_videos(video_dir, encoder, fps=2.0, fit="squash", sizes=DEFAULT_SIZES,
                 reuse=DEFAULT_REUSE, batch_size=32, frame_dir=None):
    """Return an in-memory index: a dict of arrays, plus video info and timing.

    With frame_dir, the sampled frames are also kept as JPEGs so search can look at them again.
    """
    encoder.images([np.zeros((encoder.size, encoder.size, 3), np.uint8)])  # warm up
    start = time.perf_counter()
    encode_s, vecs, rows, vid, times, videos, buf = 0.0, [], [], [], [], [], []
    n_vec = 0

    def flush():
        nonlocal encode_s
        if buf:
            t0 = time.perf_counter()
            vecs.append(encoder.images(buf))
            encode_s += time.perf_counter() - t0
            buf.clear()

    for path in list_videos(video_dir):
        n, boxes = 0, None
        try:
            for t, frame in sample_frames(path, fps):
                if boxes is None:
                    boxes = grid(*frame.shape[:2], sizes)
                    detector, last = ChangeDetector(boxes, reuse), [-1] * len(boxes)
                for i, moved in enumerate(detector.changed(frame)):
                    if moved:
                        x0, y0, x1, y1 = boxes[i]
                        buf.append(fit_frame(frame[y0:y1, x0:x1], encoder.size, fit))
                        last[i] = n_vec
                        n_vec += 1
                        if len(buf) == batch_size:
                            flush()
                if frame_dir is not None:
                    cv2.imwrite(str(frame_dir / f"{len(rows):06d}.jpg"), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                rows.append(list(last))
                vid.append(len(videos))
                times.append(t)
                n += 1
        except IOError as e:
            print(f"warning: {e}", file=sys.stderr)
        if n == 0:
            print(f"warning: no frames read from {path.name}, skipped", file=sys.stderr)
            continue
        videos.append({"id": path.stem, "frames": n, "last_time_s": round(times[-1], 3),
                       "boxes": boxes})
    flush()
    if not vecs:
        raise SystemExit("error: no readable video frames, nothing indexed")
    crop_id = np.full((len(rows), max(map(len, rows))), -1, np.int32)
    for r, row in enumerate(rows):
        crop_id[r, :len(row)] = row
    total = time.perf_counter() - start
    return {
        "vectors": np.concatenate(vecs), "crop_id": crop_id,
        "video": np.array(vid, np.int32), "time_s": np.array(times, np.float64),
        "videos": videos,
        "stats": {
            "device": encoder.device, "frames_processed": len(times),
            "crops_total": int((crop_id >= 0).sum()), "crops_encoded": n_vec,
            "indexing_s": round(total, 3), "encode_s": round(encode_s, 3),
            "other_s": round(total - encode_s, 3),
        },
    }


def build(video_dir, out_dir, encoder, fps=2.0, fit="squash", sizes=DEFAULT_SIZES,
          reuse=DEFAULT_REUSE, batch_size=32, keep_frames=True):
    out = Path(out_dir)
    frames = out / "frames"
    out.mkdir(parents=True, exist_ok=True)
    for old in frames.glob("*.jpg"):  # left over from an earlier index in the same folder
        old.unlink()
    if keep_frames:
        frames.mkdir(exist_ok=True)
    ix = embed_videos(video_dir, encoder, fps, fit, sizes, reuse, batch_size,
                      frames if keep_frames else None)
    np.savez(out / "frames.npz", vectors=ix["vectors"].astype(np.float16),
             crop_id=ix["crop_id"], video=ix["video"], time_s=ix["time_s"])
    ix["stats"]["index_bytes"] = (out / "frames.npz").stat().st_size
    ix["stats"]["frame_bytes"] = sum(f.stat().st_size for f in frames.glob("*.jpg"))
    meta = {"version": 3, "has_frames": keep_frames, "model": encoder.name, "weights": encoder.weights,
            "input_size": encoder.size, "fit": fit, "sample_fps": fps,
            "crop_sizes": [round(s, 4) for s in sizes], "reuse_threshold": reuse,
            "videos": ix["videos"], "stats": ix["stats"]}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load(index_dir):
    """Read an index. Stage 1 indexes (version 1, whole frames only) also work."""
    d = Path(index_dir)
    if not (d / "meta.json").is_file() or not (d / "frames.npz").is_file():
        raise SystemExit(f"error: no index in {d}. Run the index command first.")
    meta = json.loads((d / "meta.json").read_text())
    with np.load(d / "frames.npz") as z:
        ix = {k: z[k] for k in z.files}
    ix["vectors"] = ix["vectors"].astype(np.float32)
    if "crop_id" not in ix:
        ix["crop_id"] = np.arange(len(ix["vectors"]), dtype=np.int32)[:, None]
    ix["videos"] = meta["videos"]
    return meta, ix


def read_frame(index_dir, row):
    frame = cv2.imread(str(Path(index_dir) / "frames" / f"{row:06d}.jpg"))
    if frame is None:
        raise IOError(f"frame {row} is missing from the index")
    return frame
