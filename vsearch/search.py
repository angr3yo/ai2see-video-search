"""Rank frames for a query vector."""
from dataclasses import dataclass

import numpy as np

DEFAULT_WHOLE_WEIGHT = 0.5
DEFAULT_NOVELTY = 0.5
MAX_OVERLAP = 0.3  # a second crop may share at most this much of the smaller of the two


def score_frames(ix, qvec, whole_weight=DEFAULT_WHOLE_WEIGHT):
    """Return (score, best_crop) per frame, as in Stages 2 and 3."""
    r = rank_frames(ix, qvec, whole_weight, novelty=0.0)
    return r.scores, r.best


@dataclass
class Ranking:
    scores: np.ndarray   # one per frame
    best: np.ndarray     # index of the best matching crop per frame, 0 = whole frame
    sims: np.ndarray     # similarity of every crop of every frame, -inf where there is none
    change: np.ndarray   # sims minus what is usual at that place in that video


def rank_frames(ix, qvec, whole_weight=DEFAULT_WHOLE_WEIGHT, novelty=DEFAULT_NOVELTY):
    """score = whole_weight * whole frame + (1 - whole_weight) * best crop + novelty * largest change.

    The whole frame carries the setting and the best crop carries the detail. The change term
    compares each crop with the median of the same place over the whole video. For a fixed camera
    that removes the background, so a short event stands out from a scene that always matches a bit.
    """
    ids = ix["crop_id"]
    sims = np.where(ids >= 0, (ix["vectors"] @ qvec)[ids], -np.inf)
    change = np.full_like(sims, -np.inf)
    for v in range(len(ix["videos"])):
        rows = np.where(ix["video"] == v)[0]
        cols = np.where(ids[rows[0]] >= 0)[0] if len(rows) else []
        if len(cols):
            part = sims[np.ix_(rows, cols)]
            change[np.ix_(rows, cols)] = part - np.median(part, axis=0)
    whole = sims[:, 0]
    if ids.shape[1] == 1:
        return Ranking(whole + novelty * change[:, 0] if novelty else whole, np.zeros(len(whole), int), sims, change)
    best = sims[:, 1:].argmax(1) + 1
    if whole_weight >= 1:
        scores, best = whole, np.zeros(len(whole), int)
    else:
        scores = whole_weight * whole + (1 - whole_weight) * sims[np.arange(len(best)), best]
    if novelty:
        scores = scores + novelty * change[:, 1:].max(1)
    return Ranking(scores, best, sims, change)


def _shared(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def crops_for(ix, r, frame, n):
    """Boxes to show the verifier: the best match first, then the places that changed the most."""
    boxes = ix["videos"][ix["video"][frame]].get("boxes")
    if not boxes or not r.best[frame]:
        return []
    chosen = [int(r.best[frame])]
    for c in np.argsort(-r.change[frame], kind="stable"):
        if len(chosen) >= n or not np.isfinite(r.change[frame, c]):
            break
        if c and all(_shared(boxes[c], boxes[k]) <= MAX_OVERLAP for k in chosen):
            chosen.append(int(c))
    return [list(boxes[c]) for c in chosen]


def top_moments(ix, scores, best_crop, k=1, min_gap_s=2.0):
    """The k best frames, at least min_gap_s apart within a video so they are not near-copies."""
    picked = []
    for i in np.argsort(-scores, kind="stable"):
        if not np.isfinite(scores[i]):
            break
        v, t = ix["video"][i], ix["time_s"][i]
        if all(v != ix["video"][j] or abs(t - ix["time_s"][j]) >= min_gap_s for j in picked):
            picked.append(i)
            if len(picked) == k:
                break
    out = []
    for i in picked:
        info = ix["videos"][ix["video"][i]]
        m = {"video_id": info["id"], "time_s": round(float(ix["time_s"][i]), 3),
             "score": round(float(scores[i]), 4), "frame": int(i)}
        if best_crop[i] and "boxes" in info:
            m["box"] = list(info["boxes"][best_crop[i]])
        out.append(m)
    return out
