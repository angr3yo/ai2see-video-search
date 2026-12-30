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
ACCEPT = {(1280, 1): 0.8926, (640, 2): 0.89}  # lowest P(yes) for FOUND, by picture width and crops shown

ANCHOR_CHECKS, ANCHOR_GAP_S = 6, 1.5
ANCHOR_ACCEPT = 0.5     # an earlier or later event only has to be more likely than not
ANCHOR_SPREAD = 1.0     # keep sightings whose log-odds are within this much of the best one
VIDEO_TIE = 0.01        # also try a second video if it ranks this close to the first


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
            return self.verifier.probability(text, store.read_frame(self.index, m["frame"]), m["boxes"], self.width)
        return ask

    def _find(self, text, r, allowed=None):
        """Return (found, moments) for one event, best moment first."""
        scores = r.scores if allowed is None else np.where(allowed, r.scores, -np.inf)
        if not self.verifier:
            moments = top_moments(self.ix, scores, r.best, self.top, 2.0)
            return bool(moments), moments
        moments = top_moments(self.ix, scores, r.best, self.max_checks, MIN_GAP_S)
        return decide(self._ask(text, r), moments, self.accept)

    # -- before and after ----------------------------------------------------------------------

    def _sightings(self, text, r, video, gone):
        """Moments in one video where the other event can be seen, best first, and the number of checks."""
        inside = np.where(self.ix["video"] == video, r.scores, -np.inf)
        moments = top_moments(self.ix, inside, r.best, min(ANCHOR_CHECKS, self.max_checks), ANCHOR_GAP_S)
        if not self.verifier:
            return moments[:1], 0
        ask, seen, n = self._ask(text, r), [], 0
        for m in moments:
            n += 1
            m["p_yes"] = round(ask(m), 4)
            if m["p_yes"] >= ANCHOR_ACCEPT:
                seen.append(m)
                if gone:
                    break
        if seen:
            best = max(_log_odds(m["p_yes"]) for m in seen)
            seen = sorted((m for m in seen if _log_odds(m["p_yes"]) >= best - ANCHOR_SPREAD), key=lambda m: -m["p_yes"])
        return seen, n

    def _last_clear_view(self, r, video, frame):
        """Walk forward from a sighting until the thing no longer stands out from the rest of the video."""
        rows = np.where(self.ix["video"] == video)[0]
        s = r.scores[rows]
        i = int(np.where(rows == frame)[0][0])
        level = (s[i] + np.median(s)) / 2
        while i + 1 < len(rows) and s[i + 1] >= level:
            i += 1
        return float(self.ix["time_s"][rows[i]])

    def _find_ordered(self, plan):
        target = self._rank(plan.target)
        anchors = [self._rank(a) for a in plan.anchors]
        videos = range(len(self.ix["videos"]))
        fit = np.array([np.mean([r.scores[self.ix["video"] == v].max() if (self.ix["video"] == v).any() else -np.inf
                                 for r in (target, *anchors)]) for v in videos])
        order = [int(v) for v in np.argsort(-fit) if fit[v] >= fit.max() - VIDEO_TIE][:2]
        checks, best, events = 0, [], []
        for v in order:
            limits = []
            for text, r in zip(plan.anchors, anchors):
                seen, n = self._sightings(text, r, v, plan.gone)
                checks += n
                events.append({"event": text, "video_id": self.ix["videos"][v]["id"],
                               "seen": [{k: m.get(k) for k in ("time_s", "p_yes")} for m in seen]})
                if not seen:
                    break
                if plan.gone:
                    limits.append(self._last_clear_view(r, v, seen[0]["frame"]))
                else:
                    times = [m["time_s"] for m in seen]
                    limits.append(min(times) if plan.relation == "after" else max(times))
            if len(limits) < len(anchors):
                continue  # the other event never happens in this video
            t = self.ix["time_s"]
            limit = max(limits) if plan.relation == "after" else min(limits)
            events.append({"event": plan.target, "must_be": plan.relation, "limit_s": round(limit, 3)})
            in_order = t > limit if plan.relation == "after" else t < limit
            found, moments = self._find(plan.target, target, (self.ix["video"] == v) & in_order)
            checks += len(moments) if self.verifier else 0
            if found:
                return True, moments, checks, events
            best = best or moments
        return False, best, checks, events

    # -- one query -----------------------------------------------------------------------------

    def answer(self, q):
        """Return (answer, info). info holds timings, the number of checks and the moments looked at."""
        t0 = _clock()
        plan, events = parse(q["text"]) if self.order else None, []
        if plan and plan.relation:
            found, moments, checks, events = self._find_ordered(plan)
            t1 = t0
        else:
            r = self._rank(q["text"])
            t1 = _clock()
            found, moments = self._find(q["text"], r)
            checks = len(moments) if self.verifier else 0
        t2 = _clock()
        if found:
            top = moments[0]
            a = {"id": q["id"], "status": "FOUND", "video_id": top["video_id"], "time_s": top["time_s"],
                 "score": top.get("p_yes", top["score"])}
        else:
            a = {"id": q["id"], "status": "NOT_FOUND"}
        return a, {"total_s": t2 - t0, "search_s": t1 - t0, "verify_s": t2 - t1, "checks": checks,
                   "moments": moments, "events": events}
