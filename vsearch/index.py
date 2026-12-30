"""Build, save and load the frame index."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from .model import fit_frame
from .video import list_videos, sample_frames


def build(video_dir, out_dir, encoder, fps=2.0, fit="squash", batch_size=32):
    encoder.images([np.zeros((encoder.size, encoder.size, 3), np.uint8)])  # warm up
    start = time.perf_counter()
    encode_s, vecs, vid, times, videos = 0.0, [], [], [], []
    buf = []

    def flush():
        nonlocal encode_s
        if buf:
            t0 = time.perf_counter()
            vecs.append(encoder.images(buf))
            encode_s += time.perf_counter() - t0
            buf.clear()

    for path in list_videos(video_dir):
        n = 0
        try:
            for t, frame in sample_frames(path, fps):
                buf.append(fit_frame(frame, encoder.size, fit))
                vid.append(len(videos))
                times.append(t)
                n += 1
                if len(buf) == batch_size:
                    flush()
        except IOError as e:
            print(f"warning: {e}", file=sys.stderr)
        if n == 0:
            print(f"warning: no frames read from {path.name}, skipped", file=sys.stderr)
            continue
        videos.append({"id": path.stem, "frames": n, "last_time_s": round(times[-1], 3)})
    flush()
    if not vecs:
        raise SystemExit("error: no readable video frames, nothing indexed")
    total = time.perf_counter() - start

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "frames.npz", vectors=np.concatenate(vecs),
             video=np.array(vid, np.int32), time_s=np.array(times, np.float64))
    meta = {
        "version": 1, "model": encoder.name, "weights": encoder.weights,
        "input_size": encoder.size, "fit": fit, "sample_fps": fps, "videos": videos,
        "stats": {
            "device": encoder.device, "frames_processed": len(times),
            "indexing_s": round(total, 3), "encode_s": round(encode_s, 3),
            "decode_and_resize_s": round(total - encode_s, 3),
            "index_bytes": (out / "frames.npz").stat().st_size,
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load(index_dir):
    d = Path(index_dir)
    if not (d / "meta.json").is_file() or not (d / "frames.npz").is_file():
        raise SystemExit(f"error: no index in {d}. Run the index command first.")
    meta = json.loads((d / "meta.json").read_text())
    with np.load(d / "frames.npz") as z:
        return meta, z["vectors"], z["video"], z["time_s"]
