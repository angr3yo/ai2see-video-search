"""Stage 3, step 3: the stopping rule, replayed on the saved verifier answers. Needs no model.

    python experiments/stage3_rule.py results/stage3_verifier.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from score_answers import verdict  # noqa: E402
from vsearch.verify import ACCEPT, decide  # noqa: E402


def check_all(ask, moments):
    c = sorted(({**m, "p_yes": ask(m)} for m in moments), key=lambda m: -m["p_yes"])
    return c[0]["p_yes"] >= ACCEPT, c


d = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "results/stage3_verifier.json").read_text())
top = {q["id"]: max(m["p_yes"] for m in q["moments"]) for q in d["calibration"]}
low = min(top[q["id"]] for q in d["calibration"] if q["present"])
high = max(top[q["id"]] for q in d["calibration"] if not q["present"])
print(f"Calibration: weakest present {low:.4f}, strongest absent {high:.4f}, midpoint {(low + high) / 2:.4f}. "
      f"Cut-off used: {ACCEPT}\n")
print("| rule | set | FOUND/NOT_FOUND right | fully correct | checks per query, mean | median |\n|---|---|---|---|---|---|")
for name, rule in (("check all 12", check_all), ("stop early", decide)):
    for label, qs in (("calibration", d["calibration"]), ("assessment", d["assessment"])):
        r = [(q, *rule(lambda m: m["p_yes"], q["moments"])) for q in qs]
        right = sum(found == q["present"] for q, found, _ in r)
        full = "-"
        if label == "assessment":
            full = sum(verdict({"id": q["id"], "status": "FOUND", **c[0]} if f else
                               {"id": q["id"], "status": "NOT_FOUND"}) == "correct" for q, f, c in r)
            full = f"{full}/{len(qs)}"
        n = [len(c) for *_, c in r]
        print(f"| {name} | {label} | {right}/{len(qs)} | {full} | {np.mean(n):.1f} | {np.median(n):g} |")
