"""Regression test for Q06: the camouflage backpack was too small to see in a whole frame.

    python tests/test_small_objects.py

No footage or model download needed. A stub encoder that sees only the 224x224 input stands in
for CLIP, so the test checks the pipeline and not the model.
"""
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vsearch.crops import ChangeDetector, grid  # noqa: E402
from vsearch.index import embed_videos  # noqa: E402
from vsearch.search import score_frames, top_moments  # noqa: E402

PATCH, SIZE, W, H = 32, 224, 1920, 1080  # CLIP ViT-B/32 patch and input
BACKPACK = json.loads((ROOT / "eval/dev_labels.json").read_text())["labels"]["Q06"]["object_box"]


def inside(box, obj):
    return box[0] <= obj[0] and box[1] <= obj[1] and box[2] >= obj[2] and box[3] >= obj[3]


def height_in_input(box, obj):
    return (obj[3] - obj[1]) * SIZE / (box[3] - box[1])


class StubEncoder:
    """Vector = share of clearly red patches against everything else. Tiny objects score near 0."""
    size, device, name, weights = SIZE, "cpu", "stub", "none"

    def images(self, batch):
        out = []
        for im in batch:
            p = im.reshape(SIZE // PATCH, PATCH, SIZE // PATCH, PATCH, 3).mean((1, 3))
            red = float(((p[..., 0] - p[..., 1:].max(-1)) > 60).mean())
            out.append([red, 1 - red])
        v = np.array(out, np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def write_video(path, obj=None, start=0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for i in range(40):
        f = np.full((H, W, 3), 110, np.uint8)
        if obj and i >= start:
            cv2.rectangle(f, obj[:2], obj[2:], (0, 0, 230), -1)
        w.write(f)
    w.release()


def main():
    whole, *crops = grid(H, W)
    assert height_in_input(whole, BACKPACK) < PATCH
    seen = [height_in_input(c, BACKPACK) for c in crops if inside(c, BACKPACK)]
    assert seen and max(seen) > PATCH
    print(f"ok  backpack is {height_in_input(whole, BACKPACK):.0f}px tall in the whole frame, "
          f"{max(seen):.0f}px in its best crop (one patch is {PATCH}px)")

    bw, bh = BACKPACK[2] - BACKPACK[0], BACKPACK[3] - BACKPACK[1]
    for (h, w) in ((1080, 1920), (1072, 1920), (720, 1280), (1920, 1080)):
        s = min(h, w) / 1080
        ow, oh = int(bw * s), int(bh * s)
        boxes = grid(h, w)[1:]
        for y in range(0, h - oh, 17):
            for x in range(0, w - ow, 17):
                assert any(inside(b, (x, y, x + ow, y + oh)) for b in boxes), (h, w, x, y)
    print("ok  an object this size fits inside one crop wherever it is, at four resolutions")

    with tempfile.TemporaryDirectory() as tmp:
        write_video(Path(tmp) / "empty.mp4")
        write_video(Path(tmp) / "target.mp4", tuple(BACKPACK), start=20)  # appears at 2.0 s
        ix = embed_videos(tmp, StubEncoder())
        query = np.array([1, 0], np.float32)
        before, _ = score_frames(ix, query, whole_weight=1.0)
        after, crop = score_frames(ix, query)
        assert before.max() - before.min() < 0.02, "the whole frame should not reveal the object"
        top = top_moments(ix, after, crop)[0]
        assert top["video_id"] == "target" and top["time_s"] >= 2.0 and inside(top["box"], BACKPACK)
        print("ok  crops find the object, its video, its time and its place; the whole frame does not")
        s = ix["stats"]
        assert s["crops_encoded"] < 0.25 * s["crops_total"]
        print(f"ok  unchanged crops are skipped ({s['crops_encoded']} of {s['crops_total']} encoded)")

    det = ChangeDetector([(0, 0, W, H)], 12)
    f = np.full((H, W, 3), 110, np.uint8)
    assert det.changed(f) == [True] and det.changed(f) == [False]
    f[500:530, 900:915] = 10
    assert det.changed(f) == [True]
    print("ok  a 15x30 pixel change is enough to re-encode")
    print("all checks passed")


if __name__ == "__main__":
    main()
