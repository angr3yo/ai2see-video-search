"""Stage 3, step 1: can the similarity scores alone tell when nothing matches?

    python experiments/stage3.py --index index --queries queries.json

Each rule turns a query into one number, where higher means "more likely to be there". The cut-off
is chosen on eval/calibration.json only, then applied once to the assessment queries.
No indexing happens here: it reads the saved index.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vsearch.index import load  # noqa: E402
from vsearch.model import Encoder, clean_query  # noqa: E402
from vsearch.search import score_frames  # noqa: E402

SPLIT = re.compile(r"\s*,\s*|\s+(?:and|on|in|at|of|to|near|beside|behind|next to|above|below|between|across|"
                   r"over|past|against|through|inside|with|while|wearing|holding|carrying|toward|towards|from|as|by)\s+", re.I)


def phrases(text):
    """Rough split into the parts a match must contain, with no parser needed."""
    parts = [re.sub(r"^(?:the|a|an|some|someone|several)\s+", "", p.strip(), flags=re.I)
             for p in SPLIT.split(clean_query(text))]
    return [p for p in parts if len(p) > 2] or [clean_query(text)]


def features(ix, enc, text):
    scores, crop = score_frames(ix, enc.text(text))
    top = int(np.argmax(scores))
    other = scores[ix["video"] != ix["video"][top]]
    ids = ix["crop_id"][top]
    here = ids[ids >= 0]
    support = []
    for p in phrases(text):
        sims = ix["vectors"] @ enc.text(p)
        support.append(float((sims[here].max() - sims.mean()) / (sims.std() + 1e-9)))
    return {
        "score": float(scores[top]),
        "best crop": float((ix["vectors"][here] @ enc.text(text)).max()),
        "stands out (z)": float((scores[top] - scores.mean()) / (scores.std() + 1e-9)),
        "lead over other videos": float(scores[top] - other.max()) if len(other) else 0.0,
        "weakest phrase": min(support),
        "average phrase": float(np.mean(support)),
    }


def auc(x, y):
    """Chance that a random present query scores above a random absent one. 0.5 is guessing."""
    pos, neg = x[y], x[~y]
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def fit(x, y):
    """Cut-off with the best balanced accuracy. Ties go to the widest gap."""
    v = np.unique(x)
    best = (-1, 0, v[0] - 1e-6)
    for lo, hi in zip(v[:-1], v[1:]):
        t = (lo + hi) / 2
        acc = ((x[y] >= t).mean() + (x[~y] < t).mean()) / 2
        best = max(best, (round(float(acc), 6), float(hi - lo), float(t)))
    return best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index")
    ap.add_argument("--queries", default="queries.json")
    ap.add_argument("--out", default="results/stage3_score_rules")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    meta, ix = load(a.index)
    enc = Encoder(meta["model"], meta["weights"], a.device)
    labels = json.loads((ROOT / "eval/dev_labels.json").read_text())["labels"]
    cal = json.loads((ROOT / "eval/calibration.json").read_text())["queries"]
    test = [{**q, "present": not labels[q["id"]].get("absent")}
            for q in json.loads(Path(a.queries).read_text()) if q["id"] in labels]
    F = {q["id"]: features(ix, enc, q["text"]) for q in cal + test}
    yc, yt = (np.array([q["present"] for q in s]) for s in (cal, test))
    names = list(next(iter(F.values())))

    md = ["# Can the scores alone reject missing matches?", "",
          f"Cut-offs come from {len(cal)} calibration queries ({yc.sum()} present, {(~yc).sum()} absent). "
          f"The {len(test)} assessment queries ({yt.sum()} present, {(~yt).sum()} absent) are only used for testing.", "",
          "AUC is the chance that a present query outranks an absent one. 0.5 is guessing, 1.0 is perfect.", "",
          "| rule | AUC calibration | AUC test | cut-off | test: present kept | test: absent rejected |",
          "|---|---|---|---|---|---|"]
    summary = {}
    for n in names:
        xc, xt = (np.array([F[q["id"]][n] for q in s]) for s in (cal, test))
        t = fit(xc, yc)
        summary[n] = {"auc_calibration": auc(xc, yc), "auc_test": auc(xt, yt), "cutoff": t,
                      "present_kept": int((xt[yt] >= t).sum()), "absent_rejected": int((xt[~yt] < t).sum())}
        s = summary[n]
        md.append(f"| {n} | {s['auc_calibration']:.2f} | {s['auc_test']:.2f} | {t:.4f} | "
                  f"{s['present_kept']}/{yt.sum()} | {s['absent_rejected']}/{(~yt).sum()} |")
    for title, qs in (("Calibration queries", cal), ("Assessment queries", test)):
        md += ["", f"## {title}", "", "| id | present | " + " | ".join(names) + " |", "|" + "---|" * (2 + len(names))]
        md += [f"| {q['id']} | {'yes' if q['present'] else 'NO'} | " +
               " | ".join(f"{F[q['id']][n]:.3f}" for n in names) + " |" for q in qs]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"summary": summary, "features": F}, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
