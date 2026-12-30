"""Stage 4: what the new verifier view says about every moment it might be asked about.

    python experiments/stage4_checks.py --index index

Runs the real searcher on the calibration queries, the before/after calibration queries and the
assessment queries, but with early stopping switched off, and writes down every P(yes). The cut-off
and the before/after rule can then be chosen from the calibration part alone. The calibration
queries are repeated with the 1280-pixel frame for comparison. Results are saved after every query,
so it can be stopped and started again.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from bench import clock  # noqa: E402
from vsearch import verify  # noqa: E402
from vsearch.searcher import Searcher  # noqa: E402


class Recorder:
    """Passes checks on to the real verifier, and remembers each answer."""

    def __init__(self, ver, rows):
        self.ver, self.name, self.rows, self.tag = ver, ver.name, rows, {}
        self.known = {(r["phrase"], r["row"], r["width"], r["boxes"]): r["p_yes"] for r in rows}

    def probability(self, phrase, frame, boxes=None, width=None, row=None):
        key = (phrase, row, width, json.dumps(boxes))
        if key in self.known:
            return self.known[key]
        t0 = clock()
        p = self.ver.probability(phrase, frame, boxes, width)
        self.known[key] = p
        self.rows.append({**self.tag, "phrase": phrase, "row": row, "width": width, "boxes": key[3],
                          "p_yes": round(p, 5), "seconds": round(clock() - t0, 3)})
        return p


class Exhaustive(Searcher):
    def _ask(self, text, r):
        from vsearch import index as store
        from vsearch.search import crops_for

        def ask(m):
            boxes = crops_for(self.ix, r, m["frame"], self.n_crops)
            return self.verifier.probability(text, store.read_frame(self.index, m["frame"]), boxes, self.width,
                                             m["frame"])
        return ask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index")
    ap.add_argument("--out", default="results/stage4_checks.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, help="only the first N queries of each set, for a trial run")
    a = ap.parse_args()
    read = lambda p: json.loads((ROOT / p).read_text())  # noqa: E731
    sets = {"calibration": read("eval/calibration.json")["queries"],
            "temporal": read("eval/temporal_calibration.json")["queries"], "assessment": read("queries.json")}
    out = Path(a.out)
    saved = json.loads(out.read_text()) if out.is_file() else {"rows": [], "runs": {}}
    s = Exhaustive(a.index, a.device)
    if s.verifier is None:
        raise SystemExit("error: this experiment needs the verifier")
    s.warm_up()
    s.verifier = Recorder(s.verifier, saved["rows"])
    s.accept, verify.GIVE_UP_AFTER = 2.0, 10 ** 6   # never stop early
    plan = [(name, 640, None) for name in sets] + [("calibration", 1280, 6)]
    total = sum(len(sets[name][:a.limit]) for name, *_ in plan)
    n = 0
    for name, width, most in plan:
        s.width = width
        if most:
            s.max_checks = most
        for q in sets[name][:a.limit]:
            n += 1
            key = f"{name} {q['id']} {width}"
            if key not in saved["runs"]:
                s.verifier.tag = {"set": name, "id": q["id"]}
                _, info = s.answer(q)
                saved["runs"][key] = {"checks": info["checks"], "events": info["events"], "moments": [
                    {k: m.get(k) for k in ("video_id", "time_s", "frame", "score", "p_yes")} for m in info["moments"]]}
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(saved))
            best = saved["runs"][key]["moments"][:1]
            print(f"[{n}/{total}] {key}: " + (f"best {best[0]['p_yes']:.3f} at {best[0]['video_id']} "
                                              f"{best[0]['time_s']:.1f}s" if best else "nothing in the right order"),
                  file=sys.stderr)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
