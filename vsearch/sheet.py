"""Contact sheet: the returned frame for each query."""
import textwrap
from pathlib import Path

import cv2
import numpy as np

from .video import frame_at, list_videos

W, H, CAP = 640, 360, 96
FONT = cv2.FONT_HERSHEY_SIMPLEX


def make_sheet(video_dir, queries, answers, out, cols=2):
    paths = {p.stem: p for p in list_videos(video_dir)}
    text = {q["id"]: q["text"] for q in queries}
    cells = []
    for a in answers:
        cell = np.full((H + CAP, W, 3), 255, np.uint8)
        if a.get("video_id") in paths and a.get("time_s") is not None:
            f = frame_at(paths[a["video_id"]], a["time_s"])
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
    foot = np.full((30, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(foot, "Footage: MEVA dataset, Kitware Inc. / IARPA, CC BY 4.0. See CREDIT.txt.",
                (10, 20), FONT, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), np.vstack([grid, foot])):
        raise SystemExit(f"error: could not write {out}")
