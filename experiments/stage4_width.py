"""Stage 4: how small can the whole-frame picture given to the verifier be?

    python experiments/stage4_width.py --index index

Repeats the Stage 3 checks (same queries, moments and crops) with narrower whole frames. The crop
stays the same. Widths are tried in rotating order for every moment, so a laptop that slows down as
it warms up affects all of them equally. 1280 is re-timed on every sixth moment as the reference.
Results are saved as it goes, so it can be stopped and started again.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from bench import clock  # noqa: E402
from stage3 import auc, fit  # noqa: E402
from vsearch import index as store  # noqa: E402
from vsearch import verify  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index")
    ap.add_argument("--checks", default="results/stage3_verifier.json")
    ap.add_argument("--widths", type=int, nargs="+", default=[896, 640, 448])
    ap.add_argument("--out", default="results/stage4_width")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, help="only the first N queries of each set, for a trial run")
    a = ap.parse_args()
    d = json.loads(Path(a.checks).read_text())
    meta, ix = store.load(a.index)
    names = [v["id"] for v in ix["videos"]]
    row = {(names[v], round(float(t), 3)): i for i, (v, t) in enumerate(zip(ix["video"], ix["time_s"]))}
    ver = verify.Verifier(d["verifier"], a.device)
    spent = {"vision": 0.0}
    vision = getattr(getattr(ver.model, "model", ver.model), "visual", None)
    if vision is not None:
        vision.register_forward_pre_hook(lambda *_: spent.update(t0=clock()))
        vision.register_forward_hook(lambda *_: spent.update(vision=clock() - spent["t0"]))

    store_file = Path(a.out).with_suffix(".json")
    rows = json.loads(store_file.read_text())["rows"] if store_file.is_file() else []
    done = {(r["id"], r["video_id"], r["time_s"], r["width"]) for r in rows}
    sets = [("calibration", d["calibration"][:a.limit]), ("assessment", d["assessment"][:a.limit])]
    n = 0
    for name, qs in sets:
        for q in qs:
            for m in q["moments"]:
                n += 1
                order = a.widths[n % len(a.widths):] + a.widths[:n % len(a.widths)]
                if n % 6 == 0:
                    order.append(1280)
                frame = None
                for w in order:
                    if (q["id"], m["video_id"], m["time_s"], w) in done:
                        continue
                    if frame is None:
                        frame = store.read_frame(a.index, row[(m["video_id"], round(m["time_s"], 3))])
                        if n <= 1:
                            ver.probability(q["text"], frame, m.get("box"))  # warm up
                    verify.FRAME_WIDTH = w
                    t0 = clock()
                    p = ver.probability(q["text"], frame, m.get("box"))
                    rows.append({"set": name, "id": q["id"], "present": q["present"], "video_id": m["video_id"],
                                 "time_s": m["time_s"], "width": w, "p_yes": round(p, 5), "p_1280": m["p_yes"],
                                 "seconds": round(clock() - t0, 3), "vision_s": round(spent["vision"], 3)})
            store_file.parent.mkdir(parents=True, exist_ok=True)
            store_file.write_text(json.dumps({"verifier": d["verifier"], "rows": rows}))
            print(f"{name} {q['id']} done, {len(rows)} checks so far", file=sys.stderr)

    md = ["# Narrower whole frames for the verifier", "",
          "| width | s per check, median | of which vision | AUC calibration | AUC assessment | "
          "weakest present, calibration | strongest absent, calibration | cut-off |", "|" + "---|" * 8]
    for w in [1280, *a.widths]:
        t = [r for r in rows if r["width"] == w]
        peaks = {}
        for name, qs in sets:
            x, y = [], []
            for q in qs:
                p = [m["p_yes"] for m in q["moments"]] if w == 1280 else \
                    [r["p_yes"] for r in rows if r["width"] == w and r["id"] == q["id"]]
                x.append(max(p))
                y.append(q["present"])
            peaks[name] = (np.array(x), np.array(y))
        (xc, yc), (xt, yt) = peaks["calibration"], peaks["assessment"]
        both = yc.any() and (~yc).any() and yt.any() and (~yt).any()
        md.append(f"| {w} | {np.median([r['seconds'] for r in t]):.2f} | {np.median([r['vision_s'] for r in t]):.2f} | " +
                  (f"{auc(xc, yc):.2f} | {auc(xt, yt):.2f} | {xc[yc].min():.3f} | {xc[~yc].max():.3f} | {fit(xc, yc):.4f} |"
                   if both else "- | - | - | - | - |"))
    Path(a.out).with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
