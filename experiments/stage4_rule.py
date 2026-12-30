"""Stage 4: choose the cut-off from calibration queries, then test the whole rule on recorded checks.

    python experiments/stage4_rule.py --index index

Uses the P(yes) values saved by stage4_checks.py, so the verifier is not loaded and this takes seconds.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from stage3 import fit  # noqa: E402
from vsearch.searcher import Searcher  # noqa: E402

# Which video's setting each calibration query describes, for the held-out-video test.
SETTING = {"V1": "C01 C03 C06 C08 C12 C18 C20", "V2": "C02 C07 C13 C19 C23",
           "V3": "C04 C10 C14 C15 C16 C22", "V4": "C05 C09 C11 C17 C21 C24"}


class Replay(Searcher):
    """The real searcher, reading saved answers instead of asking the verifier."""

    def use(self, rows):
        self.saved = {(r["phrase"], r["row"]): r["p_yes"] for r in rows if r["width"] == self.width}
        self.verifier, self.missing = "saved answers", 0

    def _check(self, text, m):
        if (text, m["frame"]) not in self.saved:
            self.missing += 1
            return 0.0
        return self.saved[text, m["frame"]]


def correct(label, a):
    absent = label.get("absent") or label.get("present") is False
    if absent or a["status"] == "NOT_FOUND":
        return bool(absent) and a["status"] == "NOT_FOUND"
    if "intervals" not in label:
        return True  # calibration.json only says whether something is there
    return a["video_id"] == label["video_id"] and any(x <= a["time_s"] <= y for x, y in label["intervals"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index")
    ap.add_argument("--checks", default="results/stage4_checks.json")
    ap.add_argument("--out", default="results/stage4_rule.md")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    read = lambda p: json.loads((ROOT / p).read_text())  # noqa: E731
    d = json.loads(Path(a.checks).read_text())
    cal, tem = read("eval/calibration.json")["queries"], read("eval/temporal_calibration.json")["queries"]
    labels, queries = read("eval/dev_labels.json")["labels"], read("queries.json")

    peak = lambda q, w: max(m["p_yes"] for m in d["runs"][f"calibration {q['id']} {w}"]["moments"])  # noqa: E731
    y = np.array([q["present"] for q in cal])
    md = ["# Stage 4 decision rule", "", "## Cut-off, from the 24 calibration queries only", "",
          "| view | weakest present | strongest absent | cut-off |", "|---|---|---|---|"]
    cut = {}
    for w in (640, 1280):
        x = np.array([peak(q, w) for q in cal])
        cut[w] = float(fit(x, y))
        md.append(f"| {w} px, 2 crops | {x[y].min():.4f} | {x[~y].max():.4f} | {cut[w]:.4f} |")

    md += ["", "## Held-out videos", "", "The cut-off is chosen without one video's queries and tested on them.", "",
           "| held out | cut-off | calibration decisions right |", "|---|---|---|"]
    x = np.array([peak(q, 640) for q in cal])
    for v, ids in SETTING.items():
        out = np.array([q["id"] in ids.split() for q in cal])
        t = float(fit(x[~out], y[~out]))
        md.append(f"| {v} | {t:.4f} | {int(((x[out] >= t) == y[out]).sum())} of {out.sum()} |")

    s = Replay(a.index, a.device, verifier="none", max_checks=12)
    s.use(d["rows"])
    md += ["", "## The whole rule on the recorded checks", "",
           "| cut-off | calibration (24) | before/after calibration (10) | public queries (24) | wrong public answers |",
           "|---|---|---|---|---|"]
    rows = {}
    for t in sorted({0.80, 0.82, 0.84, round(cut[640], 4), 0.88, 0.90, 0.92}):
        s.accept, line, wrong = t, [], []
        for name, qs in (("cal", cal), ("tem", tem), ("pub", queries)):
            good = 0
            for q in qs:
                ans, info = s.answer(q)
                label = labels[q["id"]] if name == "pub" else {**q, "absent": q.get("absent") or "intervals" not in q} \
                    if name == "tem" else q
                hit = correct(label, ans)
                good += hit
                if name == "pub" and not hit:
                    wrong.append(q["id"])
                if t == round(cut[640], 4):
                    rows[q["id"]] = (ans, info["checks"], hit)
            line.append(good)
        mark = " (used)" if t == round(cut[640], 4) else ""
        md.append(f"| {t:.4f}{mark} | {line[0]} | {line[1]} | {line[2]} | {', '.join(wrong) or 'none'} |")
    md += ["", "## Every answer at the cut-off used", "", "| query | answer | P(yes) | checks | right? |", "|---|---|---|---|---|"]
    for k, (ans, n, hit) in rows.items():
        where = f"{ans['video_id']} {ans['time_s']:.1f} s" if ans["status"] == "FOUND" else "NOT_FOUND"
        md.append(f"| {k} | {where} | {ans.get('score', '-')} | {n} | {'yes' if hit else '**no**'} |")
    md += ["", f"Checks that were needed but not recorded: {s.missing}.", ""]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
