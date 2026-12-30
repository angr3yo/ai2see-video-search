"""Crop grid: the whole frame plus overlapping square crops at two sizes."""
import math

import cv2
import numpy as np

DEFAULT_SIZES = (2 / 3, 4 / 9)  # crop side as a fraction of the frame's shorter side
OVERLAP = 0.25                  # neighbouring crops share at least this much of a side
CELL = 8                        # change detection compares 8x8 pixel averages


def grid(h, w, sizes=DEFAULT_SIZES):
    """List of (x0, y0, x1, y1). Entry 0 is always the whole frame."""
    boxes = [(0, 0, w, h)]
    for f in sizes:
        side = min(round(min(h, w) * f), h, w)
        step = side * (1 - OVERLAP)
        count = lambda n: 1 if n <= side else math.ceil((n - side) / step) + 1  # noqa: E731
        for y in np.linspace(0, h - side, count(h)).round().astype(int):
            for x in np.linspace(0, w - side, count(w)).round().astype(int):
                boxes.append((int(x), int(y), int(x + side), int(y + side)))
    return boxes


class ChangeDetector:
    """Says which crops changed since they were last encoded.

    A fixed camera repeats most of its background. A crop is skipped only if fewer than two
    of its 8x8 cells moved by more than `threshold` grey levels. The comparison is with the
    last frame that was encoded, not the previous one, so slow changes still add up.
    """

    def __init__(self, boxes, threshold):
        self.boxes, self.threshold = boxes, threshold
        self.ref = [None] * len(boxes)

    def changed(self, bgr):
        if self.threshold <= 0:
            return [True] * len(self.boxes)
        h, w = bgr.shape[:2]
        small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
                           (max(1, w // CELL), max(1, h // CELL)),
                           interpolation=cv2.INTER_AREA).astype(np.int16)
        out = []
        for i, (x0, y0, x1, y1) in enumerate(self.boxes):
            now = small[y0 // CELL:max(y1 // CELL, y0 // CELL + 1),
                        x0 // CELL:max(x1 // CELL, x0 // CELL + 1)]
            ref = self.ref[i]
            moved = ref is None or int((np.abs(now - ref) > self.threshold).sum()) >= 2
            if moved:
                self.ref[i] = now
            out.append(moved)
        return out
