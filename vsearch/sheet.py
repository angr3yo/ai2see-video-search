"""Contact sheet: the returned frame for each query."""
import textwrap
from pathlib import Path

import cv2
import numpy as np

from .video import frames_at, list_videos

W, H, CAP = 640, 360, 96
FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_frames(video_dir, moments):
    """{(video_id, time_s): frame}, reading each video once."""
    want = {}
    for m in moments:
        if m.get("video_id") is not None and m.get("time_s") is not None:
            want.setdefault(m["video_id"], []).append(m["time_s"])
    return {(p.stem, t): f for p in list_videos(video_dir) if p.stem in want
            for t, f in frames_at(p, want[p.stem]).items()}


def make_sheet(video_dir, queries, answers, out, cols=2):
    frames = load_frames(video_dir, answers)
    text = {q["id"]: q["text"] for q in queries}
    cells = []
    for a in answers:
        cell = np.full((H + CAP, W, 3), 255, np.uint8)
        f = frames.get((a.get("video_id"), a.get("time_s")))
        if f is not None:
            s = min(W / f.shape[1], H / f.shape[0])
            f = cv2.resize(f, (int(f.shape[1] * s), int(f.shape[0] * s)),
                           interpolation=cv2.INTER_AREA)
            y, x = (H - f.shape[0]) // 2, (W - f.shape[1]) // 2
            cell[y:y + f.shape[0], x:x + f.shape[1]] = f
            head = f"{a['id']}  {a['video_id']}  t={a['time_s']:.2f}s  score={a['score']:.4f}"
        else:
            head = f"{a['id']}  {a['status']}"
        cv2.putText(cell, head, (10, H + 26), FONT, 0.65, (0, 0, 160), 2, cv2.LINE_AA)
        for i, line in enumerate(textwrap.wrap(text.get(a["id"], ""), 66)[:3]):
            cv2.putText(cell, line, (10, H + 50 + 20 * i), FONT, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        cells.append(cell)
    while len(cells) % cols:
        cells.append(np.full((H + CAP, W, 3), 255, np.uint8))
    grid = np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
    save(grid, out)


def make_comparison(video_dir, queries, before, after, out, k=3):
    """One row per query: top k moments before, then top k after. The box is the best crop."""
    text = {q["id"]: q["text"] for q in queries}
    after = {r["id"]: r["moments"] for r in after}
    frames = load_frames(video_dir, [m for r in before for m in r["moments"]] +
                         [m for ms in after.values() for m in ms])
    w, h, gap = 400, 225, 24
    width = 2 * k * w + gap
    head = np.full((34, width, 3), 255, np.uint8)
    for x, label in ((10, "BEFORE"), (k * w + gap + 10, "AFTER (box = best matching crop)")):
        cv2.putText(head, label, (x, 25), FONT, 0.8, (0, 0, 160), 2, cv2.LINE_AA)
    rows = [head]
    for r in before:
        row = np.full((h + 56, width, 3), 255, np.uint8)
        cv2.putText(row, f"{r['id']}  {text.get(r['id'], '')}", (10, 22), FONT, 0.6,
                    (30, 30, 30), 1, cv2.LINE_AA)
        for x0, moments in ((0, r["moments"]), (k * w + gap, after.get(r["id"], []))):
            for i, m in enumerate(moments[:k]):
                f = frames[(m["video_id"], m["time_s"])].copy()
                if m.get("box"):
                    x1, y1, x2, y2 = m["box"]
                    cv2.rectangle(f, (x1, y1), (x2, y2), (0, 255, 255), 8)
                x = x0 + i * w
                row[30:30 + h, x:x + w - 4] = cv2.resize(f, (w - 4, h), interpolation=cv2.INTER_AREA)
                cv2.putText(row, f"#{i + 1} {m['video_id']} {m['time_s']:.1f}s  {m['score']:.4f}",
                            (x + 6, h + 48), FONT, 0.5, (0, 0, 160), 1, cv2.LINE_AA)
        rows.append(row)
    save(np.vstack(rows), out)


def save(grid, out):
    foot = np.full((30, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(foot, "Footage: MEVA dataset, Kitware Inc. / IARPA, CC BY 4.0. See CREDIT.txt.",
                (10, 20), FONT, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), np.vstack([grid, foot])):
        raise SystemExit(f"error: could not write {out}")
