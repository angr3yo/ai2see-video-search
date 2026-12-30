"""Rank frames for a query vector."""
import numpy as np

DEFAULT_WHOLE_WEIGHT = 0.5


def score_frames(ix, qvec, whole_weight=DEFAULT_WHOLE_WEIGHT):
    """Return (score, best_crop) per frame.

    score = whole_weight * whole-frame similarity + (1 - whole_weight) * best crop similarity.
    The whole frame carries the setting, the best crop carries the detail.
    """
    ids = ix["crop_id"]
    sims = ix["vectors"] @ qvec
    whole = sims[ids[:, 0]]
    if ids.shape[1] == 1 or whole_weight >= 1:
        return whole, np.zeros(len(whole), int)
    crops = np.where(ids[:, 1:] >= 0, sims[ids[:, 1:]], -np.inf)
    best = crops.argmax(1)
    return whole_weight * whole + (1 - whole_weight) * crops[np.arange(len(best)), best], best + 1


def top_moments(ix, scores, best_crop, k=1, min_gap_s=2.0):
    """The k best frames, at least min_gap_s apart within a video so they are not near-copies."""
    picked = []
    for i in np.argsort(-scores, kind="stable"):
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
