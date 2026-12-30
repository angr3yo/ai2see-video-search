"""Before/after queries: splitting the request, ordering the evidence, and refusing a wrong order.

    python tests/test_order.py

No model download needed. A stand-in verifier recognises coloured blocks in a made-up clip.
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
from vsearch import searcher, verify  # noqa: E402
from vsearch.order import parse  # noqa: E402
from vsearch.search import crops_for, rank_frames  # noqa: E402

COLOURS = {"red": (0, 0, 230), "green": (0, 200, 0), "blue": (230, 0, 0)}
SCENES = [(0, 1.5, "green"), (2, 4, "red"), (5, 7, "blue"), (8, 10, "red")]


class StandIn:
    """Says yes when the block in the frame has the colour in the request."""

    name = "stand-in"

    def __init__(self, *_):
        pass

    def probability(self, query, frame, boxes=None, width=None):
        b, g, r = (int(x) for x in frame[180, 320])
        seen = "red" if r > g + 60 else "blue" if b > g + 60 else "green" if g > r + 60 else "none"
        return 0.99 if seen in query else 0.02


def check_parse():
    p = parse("Show a dog on the lawn after the red and white van has left.")
    assert (p.target, p.relation, p.anchors, p.gone) == ("a dog on the lawn", "after", ["the red and white van"], True)
    p = parse("After the bus and bicycle have gone, find a person crossing the road.")
    assert p.target == "a person crossing the road" and p.anchors == ["the bus", "the bicycle"] and p.gone
    p = parse("Find a woman opening a door before the lights go out.")
    assert (p.target, p.relation, p.anchors, p.gone) == \
        ("a woman opening a door", "before", ["the lights go out"], False)
    assert parse("Right after sitting down, show the man reading a paper.").anchors == ["a person sitting down"]
    p = parse("Show a man walking to the bench after a child has arrived there.")
    assert p.anchors == ["a child has arrived at the bench"]
    p = parse("A car stops, then the driver gets out.")
    assert (p.target, p.relation, p.anchors) == ("the driver gets out", "after", ["A car stops"])
    for plain in ("Find a man following a dog.", "Show a nurse who looks after a child.",
                  "Find a person standing before the door.", "Show a red car next to a white van."):
        assert not parse(plain).relation, plain
    print("ok  requests are split into the wanted event and the event it depends on")


def check_novelty():
    boxes = [(0, 0, 900, 600), (0, 0, 400, 400), (300, 0, 700, 400), (500, 200, 900, 600)]
    # Crop 1 always matches fairly well. Crop 3 matches only in frame 5, when something happens there.
    sims = np.tile([0.10, 0.20, 0.05, 0.05], (10, 1)).astype(np.float32)
    sims[5, 3] = 0.17
    ix = {"vectors": sims.reshape(-1, 1), "crop_id": np.arange(40).reshape(10, 4), "video": np.zeros(10, int),
          "time_s": np.arange(10) / 2, "videos": [{"id": "V", "boxes": boxes}]}
    q = np.ones(1, np.float32)
    old, new = rank_frames(ix, q, novelty=0), rank_frames(ix, q)
    assert np.ptp(old.scores) == 0 and new.scores.argmax() == 5
    assert crops_for(ix, new, 5, 1) == [[0, 0, 400, 400]]
    assert crops_for(ix, new, 5, 2) == [[0, 0, 400, 400], [500, 200, 900, 600]]
    print("ok  a brief change stands out from background that always matches, and is shown as the second crop")


def check_end_to_end():
    queries = {
        "after": "Show a red block after a blue block appears.",
        "before": "Show a red block before a blue block appears.",
        "wrong_order": "Show a green block after a blue block appears.",
        "no_anchor": "Show a blue block after a yellow block appears.",
        "repeats": "Show a blue block after a red block appears.",
        "repeats_before": "Show a blue block before a red block appears.",
        "plain": "Show a blue block.",
    }
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "v").mkdir()
        w = cv2.VideoWriter(str(t / "v" / "cam.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
        for i in range(110):
            f = np.full((360, 640, 3), 110, np.uint8)
            for a, b, c in SCENES:
                if a <= i / 10 < b:
                    f[80:280, 220:420] = COLOURS[c]
            w.write(f)
        w.release()
        (t / "q.json").write_text(json.dumps([{"id": k, "text": v} for k, v in queries.items()]))
        searcher.Verifier = StandIn
        verify.GIVE_UP_AFTER = 99  # the untrained model ranks at random, so let every moment be looked at
        for args in (["index", "--videos", t / "v", "--out", t / "ix", "--model", "ViT-B-32-quickgelu",
                      "--weights", "random", "--device", "cpu", "--crops", "none", "--reuse", "0"],
                     ["search", "--index", t / "ix", "--queries", t / "q.json", "--out", t / "a.json",
                      "--device", "cpu", "--max-checks", "30"]):
            sys.argv = ["main.py", *map(str, args)]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                cli.main()
        got = {a["id"]: a for a in json.loads((t / "a.json").read_text())}
    assert got["after"]["status"] == "FOUND" and 8 <= got["after"]["time_s"] < 10, got["after"]
    assert got["before"]["status"] == "FOUND" and 2 <= got["before"]["time_s"] < 4, got["before"]
    for k in ("repeats", "repeats_before"):
        assert got[k]["status"] == "FOUND" and 5 <= got[k]["time_s"] < 7, got[k]
    assert got["plain"]["status"] == "FOUND" and 5 <= got["plain"]["time_s"] < 7, got["plain"]
    assert got["wrong_order"] == {"id": "wrong_order", "status": "NOT_FOUND"}
    assert got["no_anchor"] == {"id": "no_anchor", "status": "NOT_FOUND"}
    print("ok  the same block is found at 8-10 s for 'after' and at 2-4 s for 'before'")
    print("ok  an event that happens twice can be the 'before' or the 'after'")
    print("ok  NOT_FOUND when both events are there in the wrong order, or one of them never happens")


if __name__ == "__main__":
    check_parse()
    check_novelty()
    check_end_to_end()
    print("all checks passed")
