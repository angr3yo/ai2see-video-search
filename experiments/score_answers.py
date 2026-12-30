"""Score answer files against eval/dev_labels.json.

    python experiments/score_answers.py results/stage2_baseline/answers.json answers.json
"""
import json
import sys
from pathlib import Path

LABELS = json.loads((Path(__file__).resolve().parent.parent / "eval/dev_labels.json").read_text())["labels"]


def hit(a):
    lab = LABELS[a["id"]]
    return a.get("video_id") == lab["video_id"] and any(s <= a["time_s"] <= e for s, e in lab["intervals"])


files = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
print("| query | " + " | ".join(sys.argv[1:]) + " |\n" + "|" + "---|" * (1 + len(files)))
for rows in zip(*files):
    print(f"| {rows[0]['id']} | " + " | ".join(
        f"{a['video_id']} {a['time_s']:.1f}s {'yes' if hit(a) else 'NO'}" for a in rows) + " |")
print("| total | " + " | ".join(f"{sum(map(hit, f))}/{len(f)}" for f in files) + " |")
