"""Score answer files against eval/dev_labels.json.

    python experiments/score_answers.py results/stage3_baseline/answers.json answers.json

correct  : right moment, or NOT_FOUND for something that is absent
wrong    : a moment that does not show the evidence
false    : a moment returned for something that is absent
lost     : NOT_FOUND for something that is there
"""
import json
import sys
from pathlib import Path

LABELS = json.loads((Path(__file__).resolve().parent.parent / "eval/dev_labels.json").read_text())["labels"]


def verdict(a):
    lab = LABELS[a["id"]]
    found = a["status"] == "FOUND"
    if lab.get("absent"):
        return "false" if found else "correct"
    if not found:
        return "lost"
    ok = a["video_id"] == lab["video_id"] and any(s <= a["time_s"] <= e for s, e in lab["intervals"])
    return "correct" if ok else "wrong"


def table(files, names):
    out = ["| query | truth | " + " | ".join(names) + " |", "|" + "---|" * (2 + len(files))]
    for rows in zip(*files):
        lab = LABELS[rows[0]["id"]]
        cells = [(f"{a['video_id']} {a['time_s']:.1f}s" if a["status"] == "FOUND" else "NOT_FOUND")
                 + f" {verdict(a)}" for a in rows]
        out.append(f"| {rows[0]['id']} | {'absent' if lab.get('absent') else lab['video_id']} | {' | '.join(cells)} |")
    present = [q for q in LABELS if not LABELS[q].get("absent")]
    for label, keep, want in (("present, correct moment", True, "correct"), ("present, wrong moment", True, "wrong"),
                              ("present, lost to NOT_FOUND", True, "lost"),
                              ("absent, rejected", False, "correct"), ("absent, false match", False, "false")):
        cells = []
        for f in files:
            sub = [a for a in f if (a["id"] in present) == keep]
            cells.append(f"{sum(verdict(a) == want for a in sub)}/{len(sub)}")
        out.append(f"| **{label}** | | {' | '.join(cells)} |")
    totals = [f"{sum(verdict(a) == 'correct' for a in f)}/{len(f)}" for f in files]
    out.append(f"| **all correct** | | {' | '.join(totals)} |")
    return "\n".join(out)


if __name__ == "__main__":
    print(table([json.loads(Path(p).read_text()) for p in sys.argv[1:]], sys.argv[1:]))
