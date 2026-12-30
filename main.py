"""Search a video archive with natural language.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
    python main.py sheet  --videos videos --queries queries.json --answers answers.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from vsearch import index as store
from vsearch.crops import DEFAULT_SIZES
from vsearch.model import DEFAULT_MODEL, DEFAULT_WEIGHTS, FITS, Encoder
from vsearch.searcher import Searcher, add_options, searcher_options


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


def parse_sizes(text):
    if text.lower() == "none":
        return ()
    try:
        sizes = tuple(float(x) for x in text.split(","))
    except ValueError:
        sizes = (0,)
    if not all(0 < s <= 1 for s in sizes):
        raise argparse.ArgumentTypeError("use 'none' or fractions such as 0.67,0.44")
    return sizes


def cmd_index(a):
    if a.fps <= 0:
        raise SystemExit("error: --fps must be positive")
    enc = Encoder(a.model, a.weights, a.device)
    meta = store.build(a.videos, a.out, enc, a.fps, a.fit, a.crops, a.reuse, a.batch_size, not a.no_frames)
    print(json.dumps({"model": meta["model"], "weights": meta["weights"], **meta["stats"]}, indent=2))


def cmd_search(a):
    queries = read_queries(a.queries)
    s = Searcher(a.index, a.device, **searcher_options(a), top=a.top)
    s.warm_up()
    answers, details, times = [], [], []
    for q in queries:
        ans, info = s.answer(q)
        answers.append(ans)
        times.append(info["total_s"])
        details.append({"id": q["id"], "status": ans["status"], "checks": info["checks"],
                        "seconds": round(info["total_s"], 3), "moments": info["moments"], "events": info["events"]})
        print(f"{q['id']}: {ans['status']} after {info['checks']} checks, {info['total_s']:.1f} s", file=sys.stderr)
    write_json(a.out, answers)
    if a.ranked:
        write_json(a.ranked, details)
    stats = {"device": s.device, "queries": len(queries), "startup_s": round(s.load_s, 3),
             "query_s_median": round(float(np.median(times)), 3) if times else None,
             "query_s_max": round(max(times), 3) if times else None,
             "verifier": s.verifier.name if s.verifier else None, "frame_width": s.width, "crops_shown": s.n_crops,
             "accept": s.accept, "max_checks": s.max_checks, "checks_total": sum(d["checks"] for d in details)}
    if a.stats:
        write_json(a.stats, stats)
    print(json.dumps(stats), file=sys.stderr)


def cmd_sheet(a):
    from vsearch.sheet import make_sheet
    make_sheet(a.videos, read_queries(a.queries), json.loads(Path(a.answers).read_text()), a.out)
    print(f"wrote {a.out}")


def cmd_compare(a):
    from vsearch.sheet import make_comparison
    make_comparison(a.videos, read_queries(a.queries), json.loads(Path(a.before).read_text()),
                    json.loads(Path(a.after).read_text()), a.out)
    print(f"wrote {a.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("index", help="embed sampled frames and save them")
    s.add_argument("--videos", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--fps", type=float, default=2.0, help="frames sampled per second of video")
    s.add_argument("--fit", choices=FITS, default="squash")
    s.add_argument("--crops", type=parse_sizes, default=DEFAULT_SIZES,
                   help="crop sizes as fractions of the short side, or 'none' (default: 2/3,4/9)")
    s.add_argument("--reuse", type=float, default=store.DEFAULT_REUSE,
                   help="skip crops whose pixels changed less than this; 0 encodes everything")
    s.add_argument("--model", default=DEFAULT_MODEL)
    s.add_argument("--weights", default=DEFAULT_WEIGHTS)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--no-frames", action="store_true",
                   help="do not keep sampled frames; smaller index, but answers cannot be checked")
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_index)

    s = sub.add_parser("search", help="answer queries from a saved index")
    s.add_argument("--index", required=True)
    s.add_argument("--queries", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--stats", help="also write timing to this JSON file")
    s.add_argument("--ranked", help="also write the top moments and their crops to this JSON file")
    s.add_argument("--top", type=int, default=1,
                   help="how many moments --ranked keeps per query when the verifier is off")
    add_options(s)
    s.add_argument("--device", default="auto")
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser("sheet", help="draw the returned frames")
    s.add_argument("--videos", required=True)
    s.add_argument("--queries", required=True)
    s.add_argument("--answers", required=True)
    s.add_argument("--out", default="contact_sheet.jpg")
    s.set_defaults(fn=cmd_sheet)

    s = sub.add_parser("compare", help="draw two --ranked files side by side")
    s.add_argument("--videos", required=True)
    s.add_argument("--queries", required=True)
    s.add_argument("--before", required=True)
    s.add_argument("--after", required=True)
    s.add_argument("--out", default="comparison.jpg")
    s.set_defaults(fn=cmd_compare)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
