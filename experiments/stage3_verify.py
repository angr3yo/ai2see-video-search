"""Stage 3, step 2: ask a vision-language model about the best candidate moments.

    python experiments/stage3_verify.py --index index --videos videos --queries queries.json

For every calibration and assessment query it takes the top candidate moments from the saved index
and records P(yes) for each. Cut-offs come from eval/calibration.json only. Results are saved as it
goes, so it can be stopped and started again.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from score_answers import verdict  # noqa: E402
from stage3 import auc, fit  # noqa: E402
from vsearch.index import load  # noqa: E402
from vsearch.model import Encoder  # noqa: E402
from vsearch.search import score_frames, top_moments  # noqa: E402
from vsearch.sheet import load_frames  # noqa: E402
from vsearch.verify import DEFAULT_VERIFIER, Verifier  # noqa: E402

KS = (1, 3, 5, 8, 12)


def report(cal, test, seconds, name):
    yc, yt = (np.array([q["present"] for q in s]) for s in (cal, test))
    peak = lambda q, k: max(m["p_yes"] for m in q["moments"][:k])  # noqa: E731
    md = [f"# Checking candidates with {name}", "",
          f"{seconds:.2f} s per candidate (median). Cut-offs come from the {len(cal)} calibration queries only.", "",
          "| candidates checked | AUC calibration | AUC test | cut-off | present, correct | present, wrong | "
          "present, lost | absent, rejected | all correct |", "|" + "---|" * 9]
    for k in KS:
        xc, xt = (np.array([peak(q, k) for q in s]) for s in (cal, test))
        t = fit(xc, yc)
        v = []
        for q, x in zip(test, xt):
            m = max(q["moments"][:k], key=lambda m: m["p_yes"])
            a = {"id": q["id"], "status": "FOUND", **m} if x >= t else {"id": q["id"], "status": "NOT_FOUND"}
            v.append((q["present"], verdict(a)))
        n = lambda p, w: sum(a == p and b == w for a, b in v)  # noqa: E731
        md.append(f"| {k} | {auc(xc, yc):.2f} | {auc(xt, yt):.2f} | {t:.3f} | {n(True, 'correct')}/{yt.sum()} | "
                  f"{n(True, 'wrong')} | {n(True, 'lost')} | {n(False, 'correct')}/{(~yt).sum()} | "
                  f"{sum(b == 'correct' for _, b in v)}/{len(v)} |")
    for title, qs in (("Calibration queries", cal), ("Assessment queries", test)):
        md += ["", f"## {title}", "", "| id | present | first candidate | P(yes) | best P(yes) in 12 | its moment |",
               "|---|---|---|---|---|---|"]
        for q in qs:
            a, b = q["moments"][0], max(q["moments"], key=lambda m: m["p_yes"])
            md.append(f"| {q['id']} | {'yes' if q['present'] else 'NO'} | {a['video_id']} {a['time_s']:.1f}s | "
                      f"{a['p_yes']:.3f} | {b['p_yes']:.3f} | {b['video_id']} {b['time_s']:.1f}s |")
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index")
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--queries", default="queries.json")
    ap.add_argument("--verifier", default=DEFAULT_VERIFIER)
    ap.add_argument("--out", default="results/stage3_verifier")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    labels = json.loads((ROOT / "eval/dev_labels.json").read_text())["labels"]
    cal = json.loads((ROOT / "eval/calibration.json").read_text())["queries"]
    test = [{**q, "present": not labels[q["id"]].get("absent")}
            for q in json.loads(Path(a.queries).read_text()) if q["id"] in labels]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    store = out.with_suffix(".json")
    saved = json.loads(store.read_text()) if store.is_file() else {}
    cache = saved.get("p_yes", {}) if saved.get("verifier") == a.verifier else {}
    spent = saved.get("seconds", []) if cache else []

    meta, ix = load(a.index)
    enc = Encoder(meta["model"], meta["weights"], a.device)
    for q in cal + test:
        q["moments"] = top_moments(ix, *score_frames(ix, enc.text(q["text"])), k=max(KS), min_gap_s=1.0)
    del enc
    gc.collect()
    print("reading candidate frames ...", file=sys.stderr)
    frames, wanted = {}, [m for q in cal + test for m in q["moments"]]
    for v in sorted({m["video_id"] for m in wanted}):  # kept as JPEG, so memory stays small
        for key, f in load_frames(a.videos, [m for m in wanted if m["video_id"] == v]).items():
            frames[key] = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
    ver = Verifier(a.verifier, a.device)

    save = lambda: store.write_text(json.dumps(  # noqa: E731
        {"verifier": a.verifier, "seconds": spent, "p_yes": cache, "calibration": cal, "assessment": test}, indent=1))
    for i, q in enumerate(cal + test, 1):
        for m in q["moments"]:
            key = f"{q['id']}|{m['video_id']}|{m['time_s']}"
            if key not in cache:
                t0 = time.perf_counter()
                frame = cv2.imdecode(frames[(m["video_id"], m["time_s"])], cv2.IMREAD_COLOR)
                cache[key] = round(ver.probability(q["text"], frame, m.get("box")), 5)
                spent.append(round(time.perf_counter() - t0, 3))
            m["p_yes"] = cache[key]
        print(f"{i}/{len(cal) + len(test)} {q['id']} best P(yes) {max(m['p_yes'] for m in q['moments']):.3f}"
              f"  {np.median(spent):.2f}s each", file=sys.stderr)
        save()
    md = report(cal, test, float(np.median(spent)), a.verifier)
    out.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
