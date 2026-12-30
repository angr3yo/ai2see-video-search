"""Search a video archive with natural language.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
    python main.py sheet  --videos videos --queries queries.json --answers answers.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from vsearch import index as store
from vsearch.model import DEFAULT_MODEL, DEFAULT_WEIGHTS, FITS, Encoder


def read_queries(path):
    try:
        items = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"error: cannot read queries: {e}")
    ok = isinstance(items, list) and all(
        isinstance(q, dict) and "id" in q and isinstance(q.get("text"), str) for q in items)
    if not ok:
        raise SystemExit("error: queries must be a JSON array of objects with id and text")
    return items


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def cmd_index(a):
    if a.fps <= 0:
        raise SystemExit("error: --fps must be positive")
    enc = Encoder(a.model, a.weights, a.device)
    meta = store.build(a.videos, a.out, enc, a.fps, a.fit, a.batch_size)
    print(json.dumps({"model": meta["model"], "weights": meta["weights"], **meta["stats"]}, indent=2))


def cmd_search(a):
    queries = read_queries(a.queries)
    t0 = time.perf_counter()
    meta, vecs, vid, times = store.load(a.index)
    enc = Encoder(meta["model"], meta["weights"], a.device)
    load_s = time.perf_counter() - t0
    enc.text("warm up")

    answers, ms = [], []
    for q in queries:
        t0 = time.perf_counter()
        scores = vecs @ enc.text(q["text"])
        best = int(np.argmax(scores))
        ms.append((time.perf_counter() - t0) * 1000)
        answers.append({
            "id": q["id"], "status": "FOUND",
            "video_id": meta["videos"][vid[best]]["id"],
            "time_s": round(float(times[best]), 3),
            "score": round(float(scores[best]), 4),
        })
    write_json(a.out, answers)
    stats = {"device": enc.device, "queries": len(queries), "startup_s": round(load_s, 3),
             "warm_query_ms_median": round(float(np.median(ms)), 2) if ms else None,
             "warm_query_ms_max": round(max(ms), 2) if ms else None}
    if a.stats:
        write_json(a.stats, stats)
    print(json.dumps(stats), file=sys.stderr)


def cmd_sheet(a):
    from vsearch.sheet import make_sheet
    make_sheet(a.videos, read_queries(a.queries), json.loads(Path(a.answers).read_text()), a.out)
    print(f"wrote {a.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("index", help="embed sampled frames and save them")
    s.add_argument("--videos", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--fps", type=float, default=2.0, help="frames sampled per second of video")
    s.add_argument("--fit", choices=FITS, default="squash")
    s.add_argument("--model", default=DEFAULT_MODEL)
    s.add_argument("--weights", default=DEFAULT_WEIGHTS)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_index)

    s = sub.add_parser("search", help="answer queries from a saved index")
    s.add_argument("--index", required=True)
    s.add_argument("--queries", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--stats", help="also write timing to this JSON file")
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser("sheet", help="draw the returned frames")
    s.add_argument("--videos", required=True)
    s.add_argument("--queries", required=True)
    s.add_argument("--answers", required=True)
    s.add_argument("--out", default="contact_sheet.jpg")
    s.set_defaults(fn=cmd_sheet)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
