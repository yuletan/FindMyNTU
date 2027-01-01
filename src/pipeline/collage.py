"""Find the pictures of a collage by its straight seams, so each one can be matched on its own.

Finds pictures side by side or in a grid, with or without a border. Does not find a small picture laid over a big one.
"""
import cv2
import numpy as np

SEAM = .85          # share of a line along which the picture must change
STEP = 14           # how much (0-255) counts as a change
SMALLEST = .18      # shortest side of a picture, as a share of the collage's longest side
MOST = 12           # pictures looked at


def _cut(im, box, full, depth=0):
    x0, y0, x1, y1 = box
    sub, best, least = im[y0:y1, x0:x1].astype(np.int16), None, int(SMALLEST * full)
    for across in (True, False):
        a = sub if across else sub.transpose(1, 0, 2)
        if a.shape[1] < 2 * least + 3:
            continue
        seam = (np.abs(a[:, 2:] - a[:, :-2]).max(2) > STEP).mean(0)[least:a.shape[1] - least]
        if len(seam) and seam.max() >= SEAM and (best is None or seam.max() > best[0]):
            best = seam.max(), across, least + int(seam.argmax()) + 1
    if best is None or depth > 5:
        return [box]
    _, across, c = best
    one, two = (((x0, y0, x0 + c - 1, y1), (x0 + c + 2, y0, x1, y1)) if across else
                ((x0, y0, x1, y0 + c - 1), (x0, y0 + c + 2, x1, y1)))
    return _cut(im, one, full, depth + 1) + _cut(im, two, full, depth + 1)


def panels(im):
    """BGR image -> boxes (x0, y0, x1, y1) of its pictures, biggest first; empty if it is a single picture."""
    s = min(1, 640 / max(im.shape[:2]))
    small = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
    boxes = _cut(small, (0, 0, small.shape[1], small.shape[0]), max(small.shape[:2]))
    if len(boxes) < 2:
        return []
    boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    return [tuple(round(v / s) for v in b) for b in boxes[:MOST]]
