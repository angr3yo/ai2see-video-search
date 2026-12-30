"""Stage 2 experiments: does searching crops find small objects, and what does it cost?

    python experiments/stage2.py --videos videos --queries queries.json

For each model it compares the whole frame alone with added medium and small crops, and two
ways of combining them. Labels come from eval/dev_labels.json, which main.py never reads.

hit      : the top frame falls inside a labelled interval
grounded : for Q06-Q09, the best crop also contains the object. Those objects are visible for a
           whole clip, so a hit alone could just mean the right room was found.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vsearch.index import embed_videos  # noqa: E402
from vsearch.model import Encoder  # noqa: E402
from vsearch.search import score_frames  # noqa: E402

MODELS = ["ViT-B-32-quickgelu:openai", "ViT-B-16:datacomp_xl_s13b_b90k", "ViT-B-16-SigLIP2:webli"]
SETUPS = [("whole frame", (), 1.0),
          ("medium crops, weight 0.5", ("medium",), 0.5),
          ("medium+small, weight 0.5", ("medium", "small"), 0.5),
          ("medium+small, crops only", ("medium", "small"), 0.0)]


def keep_levels(ix, levels):
    """Same index with the crop sizes that are not in `levels` switched off."""
    ids = ix["crop_id"].copy()
    for v, info in enumerate(ix["videos"]):
        short = min(info["boxes"][0][2:])
        for c, (x0, _, x1, _) in enumerate(info["boxes"][1:], 1):
            if ("medium" if (x1 - x0) / short > 0.55 else "small") not in levels:
                ids[ix["video"] == v, c] = -1
    return {**ix, "crop_id": ids}


def correct(label, ix):
    names = np.array([v["id"] for v in ix["videos"]])[ix["video"]]
    m = np.zeros(len(names), bool)
    for a, b in label["intervals"]:
        m |= (ix["time_s"] >= a) & (ix["time_s"] <= b)
    return m & (names == label["video_id"])


def contains(box, obj):
    w = max(0, min(box[2], obj[2]) - max(box[0], obj[0]))
    h = max(0, min(box[3], obj[3]) - max(box[1], obj[1]))
    return w * h >= 0.9 * (obj[2] - obj[0]) * (obj[3] - obj[1])


def evaluate(ix, qvecs, labels, levels, weight):
    sub, res = keep_levels(ix, levels), {}
    for q, vec in qvecs.items():
        scores, crop = score_frames(sub, vec, weight if levels else 1.0)
        good, top = correct(labels[q], ix), int(np.argmax(scores))
        info = ix["videos"][ix["video"][top]]
        r = {"video_id": info["id"], "time_s": round(float(ix["time_s"][top]), 2),
             "score": round(float(scores[top]), 4), "hit": bool(good[top]),
             "margin": None, "first_correct_rank": None}
        if good.any():
            r["margin"] = round(float(scores[good].max() - scores[~good].max()), 4)
            r["first_correct_rank"] = int(np.argmax(good[np.argsort(-scores, kind="stable")])) + 1
        if "object_box" in labels[q] and levels:
            r["grounded"] = bool(good[top]) and contains(info["boxes"][crop[top]], labels[q]["object_box"])
        res[q] = r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--queries", default="queries.json")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--out", default="results/stage2_experiments")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    labels = json.loads((ROOT / "eval/dev_labels.json").read_text())["labels"]
    queries = [q for q in json.loads(Path(a.queries).read_text()) if "video_id" in labels.get(q["id"], {})]
    ids = [q["id"] for q in queries]
    old = [i for i in ids if i <= "Q05"]
    rows, costs, reuse = [], [], None

    for k, spec in enumerate(a.models):
        name, weights = spec.rsplit(":", 1)
        print(f"-- {spec}", file=sys.stderr)
        try:
            enc = Encoder(name, weights, a.device)
            qvecs = {q["id"]: enc.text(q["text"]) for q in queries}
        except Exception as e:  # a missing tokenizer or download should not lose the other results
            print(f"   skipped: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        ix = embed_videos(a.videos, enc)
        s = ix["stats"]
        print(f"   {s['crops_encoded']} crops in {s['indexing_s']}s", file=sys.stderr)
        costs.append({"model": spec, **s, "vector_mb_float16": round(ix["vectors"].size * 2 / 1e6, 2)})
        for setup, levels, w in SETUPS:
            rows.append({"model": spec, "setup": setup, "results": evaluate(ix, qvecs, labels, levels, w)})
        if k == 0:
            full = embed_videos(a.videos, enc, reuse=0)
            _, levels, w = SETUPS[2]
            x, y = (evaluate(i, qvecs, labels, levels, w) for i in (ix, full))
            reuse = {"with_reuse": s, "without_reuse": full["stats"],
                     "same_top_frame": sum((x[i]["video_id"], x[i]["time_s"]) ==
                                           (y[i]["video_id"], y[i]["time_s"]) for i in ids),
                     "hits_with": sum(x[i]["hit"] for i in ids),
                     "hits_without": sum(y[i]["hit"] for i in ids)}

    md = ["# Stage 2 experiments", "", "`*` marks a hit. `(g)` means the best crop also contains the object.", ""]
    for spec in dict.fromkeys(r["model"] for r in rows):
        md += [f"## {spec}", "",
               f"| setup | all | Q01-Q05 | new | grounded | {' | '.join(ids)} |", "|" + "---|" * (5 + len(ids))]
        for r in (r for r in rows if r["model"] == spec):
            x = r["results"]
            g = [v["grounded"] for v in x.values() if "grounded" in v]
            hits, oh = sum(v["hit"] for v in x.values()), sum(x[i]["hit"] for i in old)
            cells = [f"{'*' if v['hit'] else ''}{v['video_id']}@{v['time_s']:g}{'(g)' if v.get('grounded') else ''}"
                     for v in (x[i] for i in ids)]
            md.append(f"| {r['setup']} | {hits}/{len(ids)} | {oh}/{len(old)} | {hits - oh}/{len(ids) - len(old)} | "
                      f"{f'{sum(g)}/{len(g)}' if g else '-'} | {' | '.join(cells)} |")
        md += ["", "Rank of the first correct frame:", "", f"| setup | {' | '.join(ids)} |", "|" + "---|" * (1 + len(ids))]
        md += [f"| {r['setup']} | {' | '.join(str(r['results'][i]['first_correct_rank']) for i in ids)} |"
               for r in rows if r["model"] == spec] + [""]
    md += ["## Cost of indexing whole frame + medium + small crops", "",
           "| model | crops encoded | of | encode s | total s | vectors MB |", "|---|---|---|---|---|---|"]
    md += [f"| {c['model']} | {c['crops_encoded']} | {c['crops_total']} | {c['encode_s']} | {c['indexing_s']} | "
           f"{c['vector_mb_float16']} |" for c in costs] + [""]
    if reuse:
        x, y = reuse["with_reuse"], reuse["without_reuse"]
        md += ["## Skipping unchanged crops (first model)", "",
               "| | crops encoded | total s | hits |", "|---|---|---|---|",
               f"| skip unchanged | {x['crops_encoded']} | {x['indexing_s']} | {reuse['hits_with']}/{len(ids)} |",
               f"| encode all | {y['crops_encoded']} | {y['indexing_s']} | {reuse['hits_without']}/{len(ids)} |", "",
               f"Same top frame for {reuse['same_top_frame']} of {len(ids)} queries.", ""]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(md))
    out.with_suffix(".json").write_text(json.dumps({"rows": rows, "costs": costs, "reuse": reuse}, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
