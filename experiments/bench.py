"""Time indexing and repeated search.

    python experiments/bench.py --label baseline --videos videos --out results/stage4_baseline

1. Builds a fresh index in its own process and times it.
2. Cold start: a new process that answers one query, timed from launch to exit.
3. Warm: loads the models once, runs one warm-up query, then several passes of the full list. Each
   query is timed from its text to its final answer, with text encoding, search, reading stored
   frames and every verification check included. The GPU is synchronized before each clock read.

No results, embeddings or model states are cached between queries or passes.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vsearch import index as store  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


def clock():
    sync()
    return time.perf_counter()


class Stage3Searcher:
    """The Stage 3 pipeline from main.py, with both models kept loaded."""

    def __init__(self, index, device="auto", **_):
        from vsearch.model import Encoder
        from vsearch.verify import Verifier
        self.index = index
        self.meta, self.ix = store.load(index)
        self.enc = Encoder(self.meta["model"], self.meta["weights"], device)
        self.ver = Verifier(device=device)
        self.device = self.enc.device

    def answer(self, q):
        from vsearch.search import score_frames, top_moments
        from vsearch.verify import CANDIDATES, MIN_GAP_S, decide
        t0 = clock()
        moments = top_moments(self.ix, *score_frames(self.ix, self.enc.text(q["text"])), CANDIDATES, MIN_GAP_S)
        t1 = clock()
        found, checked = decide(lambda m: self.ver.probability(
            q["text"], store.read_frame(self.index, m["frame"]), m.get("box")), moments)
        t2 = clock()
        top = checked[0]
        a = ({"id": q["id"], "status": "FOUND", "video_id": top["video_id"], "time_s": top["time_s"],
              "score": top["p_yes"]} if found else {"id": q["id"], "status": "NOT_FOUND"})
        return a, {"total_s": t2 - t0, "search_s": t1 - t0, "verify_s": t2 - t1, "checks": len(checked)}


def folder_bytes(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--queries", default="queries.json")
    ap.add_argument("--index", default="index_bench")
    ap.add_argument("--reuse-index", action="store_true", help="time searches on an index that already exists")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--index-args", default="", help="extra options for main.py index")
    ap.add_argument("--search-args", default="", help="extra options for main.py search, also used warm")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    queries = json.loads(Path(a.queries).read_text())
    main_py = [sys.executable, str(ROOT / "main.py")]
    git = lambda *x: subprocess.run(["git", *x], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    r = {"label": a.label, "commit": git("rev-parse", "HEAD"),
         "code_changes": git("status", "--porcelain", "--", "main.py", "vsearch") or "none",
         "machine": f"{platform.platform()} {platform.processor()}", "torch": torch.__version__,
         "queries": len(queries), "passes": a.passes, "index_args": a.index_args, "search_args": a.search_args,
         "caching": "none between queries or passes"}

    if not a.reuse_index:
        print("building the index ...", file=sys.stderr)
        t0 = time.perf_counter()
        subprocess.run([*main_py, "index", "--videos", a.videos, "--out", a.index, "--device", a.device,
                        *a.index_args.split()], check=True, stdout=subprocess.DEVNULL)
        r["index_wall_s"] = round(time.perf_counter() - t0, 2)
    meta = json.loads((Path(a.index) / "meta.json").read_text())
    r["frames_indexed"], r["index_stats"] = meta["stats"]["frames_processed"], meta["stats"]
    r["index_disk_mb"] = round(folder_bytes(a.index) / 1e6, 1)

    print("cold start ...", file=sys.stderr)
    one = out / "one_query.json"
    one.write_text(json.dumps(queries[:1]))
    t0 = time.perf_counter()
    subprocess.run([*main_py, "search", "--index", a.index, "--queries", str(one), "--out",
                    str(out / "one_answer.json"), "--device", a.device, *a.search_args.split()],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    r["cold_start_s"] = round(time.perf_counter() - t0, 2)
    r["cold_start_note"] = "new process, first query only; model files may already be in the disk cache"
    one.unlink()
    (out / "one_answer.json").unlink()

    try:
        from vsearch.searcher import Searcher, options
        kw = options(a.search_args.split())
    except ImportError:
        Searcher, kw = Stage3Searcher, {}
    s = Searcher(a.index, device=a.device, **kw)
    r["device"] = s.device
    s.answer({"id": "warm", "text": "a person near a table"})  # the one warm-up
    rows, first, same = [], None, True
    for p in range(a.passes):
        answers = []
        for q in queries:
            ans, t = s.answer(q)
            answers.append(ans)
            rows.append({"pass": p + 1, "id": q["id"],
                         **{k: round(v, 4) for k, v in t.items() if isinstance(v, (int, float))}})
            print(f"pass {p + 1} {q['id']} {ans['status']:<9} {t['total_s']:6.2f}s  {t['checks']} checks",
                  file=sys.stderr)
        first = first or answers
        same &= [{k: v for k, v in x.items() if k != "score"} for x in answers] == \
                [{k: v for k, v in x.items() if k != "score"} for x in first]
        r["rows"] = rows
        (out / "bench.json").write_text(json.dumps(r, indent=1))
    tot = np.array([x["total_s"] for x in rows])
    r["warm"] = {"measurements": len(tot), "median_s": round(float(np.median(tot)), 3),
                 "p95_s": round(float(np.percentile(tot, 95)), 3), "mean_s": round(float(tot.mean()), 3),
                 "max_s": round(float(tot.max()), 3),
                 "search_median_s": round(float(np.median([x["search_s"] for x in rows])), 4),
                 "verify_share": round(float(sum(x["verify_s"] for x in rows) / tot.sum()), 4),
                 "checks_per_query": round(float(np.mean([x["checks"] for x in rows])), 2),
                 "seconds_per_check": round(float(sum(x["verify_s"] for x in rows) /
                                                  max(1, sum(x["checks"] for x in rows))), 3),
                 "median_s_by_pass": [round(float(np.median([x["total_s"] for x in rows if x["pass"] == p + 1])), 3)
                                      for p in range(a.passes)],
                 "same_answers_every_pass": same}
    (out / "bench.json").write_text(json.dumps(r, indent=1))
    (out / "answers.json").write_text(json.dumps(first, indent=2) + "\n")
    w = r["warm"]
    md = [f"# Benchmark: {a.label}", "", "| Measure | Value |", "|---|---|",
          f"| Commit | `{r['commit'][:12]}`, uncommitted code changes: {'no' if r['code_changes'] == 'none' else 'YES'} |",
          f"| Device | {r['device']} |", f"| Indexed frames | {r['frames_indexed']} |",
          f"| Index build, whole process | {r.get('index_wall_s', 'not measured')} s |",
          f"| Index on disk | {r['index_disk_mb']} MB |", f"| Cold start | {r['cold_start_s']} s |",
          f"| Warm median, {len(tot)} timings | {w['median_s']} s |", f"| Warm p95 | {w['p95_s']} s |",
          f"| Warm mean / max | {w['mean_s']} s / {w['max_s']} s |",
          f"| Median by pass | {', '.join(map(str, w['median_s_by_pass']))} s |",
          f"| Share of time in verification | {100 * w['verify_share']:.1f}% |",
          f"| Checks per query, seconds per check | {w['checks_per_query']}, {w['seconds_per_check']} s |",
          f"| Same answers in every pass | {'yes' if same else 'NO'} |", f"| Caching | {r['caching']} |", ""]
    (out / "bench.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
