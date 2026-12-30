"""Stage 1 experiments: sampling rate, frame fit, prompts, model size, and a Q05 ablation.

    python experiments/stage1.py --videos videos --queries queries.json

Changes one factor at a time from the default setup. Scores use eval/dev_labels.json,
which main.py never reads.

hit@1  : the top frame falls inside a labelled interval
margin : best correct score minus best wrong score. Positive means a hit; the size shows
         how safe it is, which says more than hit@1 when there are only five queries.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vsearch.model import FITS, TEMPLATES, Encoder, fit_frame  # noqa: E402
from vsearch.video import list_videos, sample_frames  # noqa: E402

MAX_FPS = 4


def embed(videos, enc, fits):
    out = {f: [] for f in fits}
    vid, times = [], []
    buf = {f: [] for f in fits}

    def flush():
        for f in fits:
            if buf[f]:
                out[f].append(enc.images(buf[f]))
                buf[f].clear()

    for p in videos:
        for t, frame in sample_frames(p, MAX_FPS):
            vid.append(p.stem)
            times.append(t)
            for f in fits:
                buf[f].append(fit_frame(frame, enc.size, f))
            if len(buf[fits[0]]) == 32:
                flush()
    flush()
    return {f: np.concatenate(v) for f, v in out.items()}, np.array(vid), np.array(times)


def subsample(vid, times, fps):
    """Indices that direct sampling at fps would keep."""
    keep = []
    for v in dict.fromkeys(vid):
        k = 0
        for i in np.where(vid == v)[0]:
            if times[i] + 1e-6 >= k / fps:
                keep.append(i)
                k = int((times[i] + 1e-6) * fps) + 1
    return np.array(keep)


def correct_mask(label, vid, times):
    m = np.zeros(len(times), bool)
    for a, b in label["intervals"]:
        m |= (times >= a) & (times <= b)
    return m & (vid == label["video_id"])


def judge(scores, good, vid, times):
    top = int(np.argmax(scores))
    order = np.argsort(-scores)
    return {"video_id": str(vid[top]), "time_s": round(float(times[top]), 2),
            "score": round(float(scores[top]), 4), "hit": bool(good[top]),
            "margin": round(float(scores[good].max() - scores[~good].max()), 4)
            if good.any() and (~good).any() else None,
            "first_correct_rank": int(np.argmax(good[order])) + 1 if good.any() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="videos")
    ap.add_argument("--queries", default="queries.json")
    ap.add_argument("--labels", default=str(ROOT / "eval/dev_labels.json"))
    ap.add_argument("--models", nargs="+",
                    default=["ViT-B-32-quickgelu:openai", "ViT-B-16-quickgelu:openai"])
    ap.add_argument("--out", default="results/stage1_experiments")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    labels = json.loads(Path(a.labels).read_text())["labels"]
    queries = [q for q in json.loads(Path(a.queries).read_text()) if "video_id" in labels.get(q["id"], {})]
    if not queries:
        raise SystemExit("error: none of the queries have a label")
    videos = list_videos(a.videos)
    rows, ablation = [], []

    def run(group, name, V, vid, times, qvec):
        res = {q["id"]: judge(V @ qvec(q), correct_mask(labels[q["id"]], vid, times), vid, times)
               for q in queries}
        rows.append({"group": group, "setting": name, "frames": len(times), "results": res,
                     "hits": sum(r["hit"] for r in res.values())})

    for k, spec in enumerate(a.models):
        model, weights = spec.rsplit(":", 1)
        print(f"embedding with {spec} ...", file=sys.stderr)
        enc = Encoder(model, weights, a.device)
        t0 = time.perf_counter()
        E, vid, times = embed(videos, enc, list(FITS) if k == 0 else ["squash"])
        print(f"  done in {time.perf_counter() - t0:.1f}s", file=sys.stderr)
        cache = {q["id"]: enc.text(q["text"]) for q in queries}
        full = lambda q, c=cache: c[q["id"]]  # noqa: E731
        two = subsample(vid, times, 2)
        run("model", spec, E["squash"][two], vid[two], times[two], full)
        if k:
            continue
        for fps in (0.2, 0.5, 1, 2, 4):
            s = subsample(vid, times, fps)
            run("sampling", f"{fps} fps", E["squash"][s], vid[s], times[s], full)
        for f in FITS:
            run("fit", f, E[f][two], vid[two], times[two], full)
        run("prompt", "raw text", E["squash"][two], vid[two], times[two],
            lambda q: enc.text(q["text"], clean=False, templates=("{}",)))
        run("prompt", "command removed", E["squash"][two], vid[two], times[two],
            lambda q: enc.text(q["text"], templates=("{}",)))
        run("prompt", f"command removed + {len(TEMPLATES)} templates",
            E["squash"][two], vid[two], times[two], full)

        q5 = next((q for q in queries if q["id"] == "Q05"), None)
        if q5:
            good = correct_mask(labels["Q05"], vid[two], times[two])
            for text in (q5["text"], "a pedestrian walking left across the foreground",
                         "a pedestrian walking across a parking lot",
                         "the bus and bicycle are gone", "a bus and a bicycle"):
                r = judge(E["squash"][two] @ enc.text(text), good, vid[two], times[two])
                ablation.append({"text": text, **r})

    ids = [q["id"] for q in queries]
    md = ["# Stage 1 experiments", "",
          "Default: first model, 2 fps, squash, command removed + templates. One factor changes per group.",
          "Each cell is `video@time (margin)`. A positive margin is a hit.", ""]
    for g in dict.fromkeys(r["group"] for r in rows):
        md += [f"## {g}", "", "| setting | frames | hit@1 | " + " | ".join(ids) + " |",
               "|" + "---|" * (3 + len(ids))]
        for r in (r for r in rows if r["group"] == g):
            cells = [f"{x['video_id']}@{x['time_s']} ({x['margin']:+.4f})" if x["margin"] is not None
                     else f"{x['video_id']}@{x['time_s']} (n/a)" for x in (r["results"][i] for i in ids)]
            md.append(f"| {r['setting']} | {r['frames']} | {r['hits']}/{len(ids)} | " + " | ".join(cells) + " |")
        md.append("")
    if ablation:
        md += ["## Q05 wording test", "",
               "| text | top frame | hit | rank of first correct frame |", "|---|---|---|---|"]
        md += [f"| {r['text']} | {r['video_id']}@{r['time_s']} | {'yes' if r['hit'] else 'no'} | "
               f"{r['first_correct_rank']} |" for r in ablation] + [""]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(md))
    out.with_suffix(".json").write_text(json.dumps({"rows": rows, "q05_wording": ablation}, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
