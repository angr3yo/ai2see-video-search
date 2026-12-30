"""The full search: rank moments, put events in order, and check the evidence.

main.py and experiments/bench.py both use this class, so what is timed is what runs.
"""
import argparse
import math
import sys
import time

import numpy as np
import torch

from . import index as store
from .model import Encoder
from .order import parse
from .search import DEFAULT_NOVELTY, DEFAULT_WHOLE_WEIGHT, crops_for, rank_frames, top_moments
from .verify import CANDIDATES, DEFAULT_VERIFIER, MIN_GAP_S, Verifier, decide

DEFAULT_WIDTH, DEFAULT_CROPS = 640, 2
CPU_CHECKS = 4  # a check takes many seconds without a GPU, so look at fewer moments there
# Lowest P(yes) for FOUND, by picture width and crops shown. Each is the midpoint between the weakest
# present and the strongest absent query in eval/calibration.json, measured with that view.
ACCEPT = {(1280, 1): 0.8926, (1280, 2): 0.8342, (640, 2): 0.8584}

ANCHOR_CHECKS, ANCHOR_GAP_S = 6, 1.5
ANCHOR_ACCEPT = 0.5     # the other event only has to be more likely than not
ANCHOR_SURE = 0.97      # stop looking for it after a sighting this clear
ANCHOR_SPREAD = 1.0     # other sightings count if their log-odds are within this much of the clearest
VIDEO_TIE = 0.01        # also look in a second video if it ranks this close to the first


def add_options(p):
    p.add_argument("--verifier", default=DEFAULT_VERIFIER,
                   help="vision-language model that accepts or rejects moments, or 'none'")
    p.add_argument("--accept", type=float, help="lowest P(yes) that counts as FOUND")
    p.add_argument("--frame-width", type=int, default=DEFAULT_WIDTH, help="whole-frame width shown to the verifier")
    p.add_argument("--crops-shown", type=int, default=DEFAULT_CROPS, help="zoomed-in crops shown to the verifier")
    p.add_argument("--max-checks", type=int,
                   help=f"moments checked per event at most (default {CANDIDATES}, or {CPU_CHECKS} on a CPU)")
    p.add_argument("--whole-weight", type=float, default=DEFAULT_WHOLE_WEIGHT,
                   help="weight of the whole frame against its best crop (1 = whole frame only)")
    p.add_argument("--novelty", type=float, default=DEFAULT_NOVELTY,
                   help="weight of what changed at a place compared with the rest of the video")
    p.add_argument("--no-order", action="store_true", help="treat before/after queries like any other")


def searcher_options(a):
    p = argparse.ArgumentParser()
    add_options(p)
    return {k: getattr(a, k) for k in vars(p.parse_args([]))}


def options(argv):
    p = argparse.ArgumentParser()
    add_options(p)
    return vars(p.parse_args(argv))


def _clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()
    return time.perf_counter()


def _log_odds(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


class Searcher:
    def __init__(self, index, device="auto", verifier=DEFAULT_VERIFIER, accept=None, frame_width=DEFAULT_WIDTH,
                 crops_shown=DEFAULT_CROPS, max_checks=None, whole_weight=DEFAULT_WHOLE_WEIGHT,
                 novelty=DEFAULT_NOVELTY, no_order=False, top=3):
        t0 = _clock()
        self.index = index
        self.meta, self.ix = store.load(index)
        self.enc = Encoder(self.meta["model"], self.meta["weights"], device)
        self.device = self.enc.device
        self.width, self.n_crops, self.top = frame_width, crops_shown, max(1, top)
        self.max_checks = max(1, max_checks or (CPU_CHECKS if self.device == "cpu" else CANDIDATES))
        self.whole_weight, self.novelty, self.order = whole_weight, novelty, not no_order
        self.accept = accept if accept is not None else ACCEPT.get((frame_width, crops_shown), ACCEPT[(640, 2)])
        self._asked = {}
        self.verifier = None
        if verifier.lower() != "none":
            if not self.meta.get("has_frames"):
                print("warning: this index has no stored frames, so answers are not checked", file=sys.stderr)
            else:
                try:
                    self.verifier = Verifier(verifier, device)
                except Exception as e:
                    print(f"WARNING: could not load the verifier ({type(e).__name__}: {e}).\n"
                          "WARNING: answers are NOT checked, so only event order can give NOT_FOUND.",
                          file=sys.stderr)
        self.load_s = _clock() - t0

    def warm_up(self):
        self.enc.text("warm up")
        if self.verifier:
            self.verifier.probability("warm up", store.read_frame(self.index, 0), width=self.width)

    # -- one event -----------------------------------------------------------------------------

    def _rank(self, text):
        return rank_frames(self.ix, self.enc.text(text), self.whole_weight, self.novelty)

    def _ask(self, text, r):
        def ask(m):
            m["boxes"] = crops_for(self.ix, r, m["frame"], self.n_crops)
            key = (text, m["frame"])
            if key not in self._asked:  # remembered within one query only
                self._asked[key] = self._check(text, m)
            return self._asked[key]
        return ask

    def _check(self, text, m):
        return self.verifier.probability(text, store.read_frame(self.index, m["frame"]), m["boxes"], self.width)

    def _find(self, text, r, allowed=None):
        """Return (found, moments) for one event, best moment first."""
        scores = r.scores if allowed is None else np.where(allowed, r.scores, -np.inf)
        if not self.verifier:
            moments = top_moments(self.ix, scores, r.best, self.top, 2.0)
            return bool(moments), moments
        moments = top_moments(self.ix, scores, r.best, self.max_checks, MIN_GAP_S)
        return decide(self._ask(text, r), moments, self.accept)

    # -- before and after ----------------------------------------------------------------------

    def _sightings(self, text, r, video, stop_when_sure):
        """Moments in one video where the other event can be seen, clearest first."""
        inside = np.where(self.ix["video"] == video, r.scores, -np.inf)
        moments = top_moments(self.ix, inside, r.best, min(ANCHOR_CHECKS, self.max_checks), ANCHOR_GAP_S)
        if not self.verifier:
            return moments[:1]
        ask, seen = self._ask(text, r), []
        for m in moments:
            m["p_yes"] = round(ask(m), 4)
            if m["p_yes"] >= ANCHOR_ACCEPT:
                seen.append(m)
                if stop_when_sure and m["p_yes"] >= ANCHOR_SURE:
                    break
        return sorted(seen, key=lambda m: -m["p_yes"])

    def _last_clear_view(self, r, video, frame):
        """Walk forward from a sighting until the thing no longer stands out from the rest of the video."""
        rows = np.where(self.ix["video"] == video)[0]
        s = r.scores[rows]
        i = int(np.where(rows == frame)[0][0])
        level = (s[i] + np.median(s)) / 2
        while i + 1 < len(rows) and s[i + 1] >= level:
            i += 1
        return float(self.ix["time_s"][rows[i]])

    def _limits(self, plan, anchors, videos, clearest):
        """Where the target may be: (video, time the relation is measured from, sightings), best evidence first."""
        out = []
        for v in videos:
            seen = [self._sightings(text, r, v, clearest) for text, r in zip(plan.anchors, anchors)]
            if not all(seen):
                continue  # the other event never happens in this video
            if plan.gone:
                limit = max(self._last_clear_view(r, v, x[0]["frame"]) for r, x in zip(anchors, seen))
            elif clearest:
                limit = seen[0][0]["time_s"]
            else:
                near = _log_odds(seen[0][0].get("p_yes", 1)) - ANCHOR_SPREAD
                limit = (min if plan.relation == "after" else max)(
                    m["time_s"] for m in seen[0] if _log_odds(m.get("p_yes", 1)) >= near)
            out.append((np.mean([x[0].get("p_yes", 0) for x in seen]), v, limit, seen))
        return [x[1:] for x in sorted(out, key=lambda x: -x[0])]

    def _find_ordered(self, plan):
        """Find the other event first, then look for the target only on the correct side of it.

        The clearest sighting of the other event decides where to look. It may happen more than once, so if
        nothing is accepted there, sightings that are nearly as clear count too: "after" then means after the
        earliest of them, and "before" means before the latest.
        """
        target = self._rank(plan.target)
        anchors = [self._rank(a) for a in plan.anchors]
        video, time_s = self.ix["video"], self.ix["time_s"]
        fit = {int(v): np.mean([r.scores[video == v].max() for r in (target, *anchors)]) for v in np.unique(video)}
        videos = sorted((v for v in fit if fit[v] >= max(fit.values()) - VIDEO_TIE), key=lambda v: -fit[v])[:2]
        events, tried, best = [], set(), []
        for clearest in (True, False):
            for v, limit, seen in self._limits(plan, anchors, videos, clearest):
                if (v, limit) in tried:
                    continue
                tried.add((v, limit))
                events.append({"events": plan.anchors, "video_id": self.ix["videos"][v]["id"],
                               "look": plan.relation, "time_s": round(limit, 3),
                               "seen": [{k: m.get(k) for k in ("time_s", "p_yes")} for x in seen for m in x]})
                side = time_s > limit if plan.relation == "after" else time_s < limit
                found, moments = self._find(plan.target, target, (video == v) & side)
                if found:
                    return True, moments, events
                best = best or moments
            if plan.gone:
                break
        return False, best, events

    # -- one query -----------------------------------------------------------------------------

    def answer(self, q):
        """Return (answer, info). info holds timings, the number of checks and the moments looked at."""
        t0 = _clock()
        self._asked = {}
        plan, events = parse(q["text"]) if self.order else None, []
        if plan and plan.relation:
            found, moments, events = self._find_ordered(plan)
            t1 = t0
        else:
            r = self._rank(q["text"])
            t1 = _clock()
            found, moments = self._find(q["text"], r)
        t2 = _clock()
        if found:
            top = moments[0]
            a = {"id": q["id"], "status": "FOUND", "video_id": top["video_id"], "time_s": top["time_s"],
                 "score": top.get("p_yes", top["score"])}
        else:
            a = {"id": q["id"], "status": "NOT_FOUND"}
        return a, {"total_s": t2 - t0, "search_s": t1 - t0, "verify_s": t2 - t1, "checks": len(self._asked),
                   "moments": moments, "events": events}
