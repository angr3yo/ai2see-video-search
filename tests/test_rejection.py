"""Rejection logic: accept, keep looking, give up, and the NOT_FOUND format.

    python tests/test_rejection.py

No model download needed. A stand-in answers P(yes), so this checks the rule and not the model.
"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import main as cli  # noqa: E402
from vsearch import searcher  # noqa: E402
from vsearch.verify import ACCEPT, decide, views  # noqa: E402


def run(probabilities):
    asked = []

    def ask(m):
        asked.append(m["n"])
        return probabilities[m["n"]]
    found, checked = decide(ask, [{"n": i} for i in range(len(probabilities))])
    return found, checked[0]["n"] if checked else None, len(asked)


class StandIn:
    """Says yes only to frames that contain a red block, and only when asked about red."""

    name = "stand-in"

    def __init__(self, *_):
        pass

    def probability(self, query, frame, boxes=None, width=None):
        red = ((frame[..., 2].astype(int) - frame[..., 0]) > 100).any()
        return 0.99 if red and "red" in query else 0.02


def main():
    hi, mid, lo = 0.99, 0.6, 0.1
    assert run([hi, hi, hi]) == (True, 0, 1)
    print("ok  stops at the first acceptable moment")
    assert run([lo, lo, lo, hi]) == (False, 0, 3)
    print("ok  gives up after three clear noes")
    assert run([mid, lo, lo, lo, hi]) == (True, 4, 5)
    print("ok  keeps looking while one moment is still plausible")
    assert run([mid] * 12)[0] is False and run([mid] * 12)[2] == 12
    assert run([round(ACCEPT, 4)])[0] is True and run([ACCEPT - 0.001])[0] is False
    print("ok  plausible is not enough to be FOUND, and the cut-off itself counts as FOUND")
    big = np.zeros((1080, 1920, 3), np.uint8)
    frame, crop = views(big, (0, 0, 480, 480))
    assert frame.shape == (720, 1280, 3) and crop.shape == (448, 448, 3)
    frame, *crops = views(big, [(0, 0, 480, 480), (900, 0, 1380, 480)], 640)
    assert frame.shape == (360, 640, 3) and [c.shape for c in crops] == [(448, 448, 3)] * 2
    print("ok  the verifier sees the whole frame and its crops, at the width it is given")

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "v").mkdir()
        w = cv2.VideoWriter(str(t / "v" / "cam.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
        for i in range(60):
            f = np.full((360, 640, 3), 110, np.uint8)
            if i >= 30:
                f[100:200, 300:400] = (0, 0, 230)
            w.write(f)
        w.release()
        (t / "q.json").write_text(json.dumps([{"id": "a", "text": "Find a red block."},
                                              {"id": "b", "text": "Find a blue dog."}]))
        searcher.Verifier = StandIn
        for args in (["index", "--videos", t / "v", "--out", t / "ix", "--model", "ViT-B-32-quickgelu",
                      "--weights", "random", "--device", "cpu", "--crops", "none", "--reuse", "0"],
                     ["search", "--index", t / "ix", "--queries", t / "q.json", "--out", t / "a.json",
                      "--device", "cpu"]):
            sys.argv = ["main.py", *map(str, args)]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                cli.main()
        a, b = json.loads((t / "a.json").read_text())
        assert set(a) == {"id", "status", "video_id", "time_s", "score"}
        assert a["status"] == "FOUND" and a["time_s"] >= 3.0
        assert b == {"id": "b", "status": "NOT_FOUND"}
    print("ok  end to end: FOUND at the right time, and exactly {id, status} for NOT_FOUND")
    print("all checks passed")


if __name__ == "__main__":
    main()
