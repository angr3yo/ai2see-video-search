"""End-to-end checks on synthetic videos. No footage or model download needed.

    python tests/check_pipeline.py

Every synthetic frame carries its own frame number as a barcode, so a returned timestamp
can be checked against the pixels it claims to describe.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vsearch.model import clean_query  # noqa: E402
from vsearch.video import frame_at, sample_frames  # noqa: E402

BITS = 10


def write_video(path, fps, n):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    assert w.isOpened(), "OpenCV cannot write mp4 here"
    for i in range(n):
        f = np.full((360, 640, 3), 90, np.uint8)
        for b in range(BITS):
            f[100:260, b * 64:(b + 1) * 64] = 255 if (i >> b) & 1 else 0
        w.write(f)
    w.release()


def barcode(f):
    return sum(1 << b for b in range(BITS) if f[180, b * 64 + 32].mean() > 127)


def run(*args):
    r = subprocess.run([sys.executable, str(ROOT / "main.py"), *map(str, args)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        vids = tmp / "clips"
        vids.mkdir()
        specs = {"cam_a": (30, 200), "cam_b": (25, 130), "cam_c": (29.97, 95)}
        for name, (fps, n) in specs.items():
            write_video(vids / f"{name}.mp4", fps, n)

        for name, (fps, n) in specs.items():
            p = vids / f"{name}.mp4"
            got = list(sample_frames(p, 2))
            for t, f in got:
                assert abs(barcode(f) / fps - t) < 0.002, (name, t, barcode(f))
            assert len(got) == int((n - 1) / fps * 2) + 1, (name, len(got))
            assert barcode(frame_at(p, got[-1][0])) == barcode(got[-1][1])
        print("ok  timestamps match the frame shown, at 30, 25 and 29.97 fps")

        assert clean_query("Find someone riding a bicycle.") == "someone riding a bicycle"
        assert clean_query("Show me a bus") == "a bus"
        assert clean_query("A showroom") == "A showroom"
        print("ok  query cleaning only removes the leading command")

        idx, qs, out = tmp / "idx", tmp / "q.json", tmp / "out" / "a.json"
        run("index", "--videos", vids, "--out", idx, "--model", "ViT-B-32-quickgelu",
            "--weights", "random", "--device", "cpu")
        shutil.rmtree(vids)
        queries = [{"id": "z9", "text": "Find a dog."}, {"id": "a1", "text": "unicode: café"},
                   {"id": 7, "text": ""}]
        qs.write_text(json.dumps(queries), encoding="utf-8")
        run("search", "--index", idx, "--queries", qs, "--out", out, "--device", "cpu",
            "--verifier", "none")
        ans = json.loads(out.read_text())
        assert [a["id"] for a in ans] == ["z9", "a1", 7]
        for a in ans:
            assert set(a) == {"id", "status", "video_id", "time_s", "score"}
            assert a["status"] == "FOUND" and a["video_id"] in specs and -1 <= a["score"] <= 1
        print("ok  a second process answers from the saved index after the videos are deleted")
        print("ok  one answer per query, same order, correct fields")
        qs.write_text("[]")
        run("search", "--index", idx, "--queries", qs, "--out", out, "--device", "cpu",
            "--verifier", "none")
        assert json.loads(out.read_text()) == []
        print("ok  empty query list")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("all checks passed")


if __name__ == "__main__":
    main()
