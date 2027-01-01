"""Measure each sampled frame once, then decide keep or reject from the measurements alone."""
import re

import cv2
import imagehash
import numpy as np
from PIL import Image

from .common import ROOT, load_config

# COCO classes that make a close-up "not a place" when they fill the frame.
CLOSE_UPS = {"banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut",
             "cake", "bowl", "cup", "fork", "knife", "spoon", "bottle", "wine glass", "laptop",
             "keyboard", "mouse", "cell phone", "book", "remote"}
_detectors = None


def _load_detectors():
    global _detectors
    if _detectors is None:
        from mediapipe.tasks import python as t
        from mediapipe.tasks.python import vision as v
        cfg = load_config()
        models = ROOT / cfg["paths"]["models"]

        def opts(name):
            return t.BaseOptions(model_asset_buffer=(models / name).read_bytes())
        _detectors = (
            v.ObjectDetector.create_from_options(v.ObjectDetectorOptions(
                base_options=opts("efficientdet_lite0.tflite"),
                score_threshold=cfg["filter"]["person_score_min"])),
            v.FaceDetector.create_from_options(v.FaceDetectorOptions(
                base_options=opts("blaze_face_short_range.tflite"))))
    return _detectors


def blur_effect(gray):
    """Crete et al. 2007: 0 is sharp, 1 is blurred. It depends far less on texture than the Laplacian does."""
    g = gray.astype(np.float32)
    scores = []
    for axis, k in ((0, (1, 11)), (1, (11, 1))):
        d = np.abs(np.diff(g, axis=axis))
        lost = np.maximum(0, d - np.abs(np.diff(cv2.blur(g, k), axis=axis)))
        scores.append(1 - lost.sum() / max(d.sum(), 1e-6))
    return float(max(scores))


def _pct(boxes, w, h):
    """Percent of the frame covered by the union of the boxes."""
    mask = np.zeros((h, w), bool)
    for b in boxes:
        mask[max(b.origin_y, 0):b.origin_y + b.height, max(b.origin_x, 0):b.origin_x + b.width] = True
    return round(float(mask.mean()) * 100, 2)


def _inside(box, others):
    """Largest share of `box` that lies inside one of the other boxes."""
    best = 0.0
    for o in others:
        w = min(box.origin_x + box.width, o.origin_x + o.width) - max(box.origin_x, o.origin_x)
        h = min(box.origin_y + box.height, o.origin_y + o.height) - max(box.origin_y, o.origin_y)
        best = max(best, max(w, 0) * max(h, 0) / (box.width * box.height))
    return best


def measure(path):
    import mediapipe as mp
    im = cv2.imread(str(path))
    if im is None:
        raise ValueError(f"cannot read {path}")
    h, w = im.shape[:2]
    if max(h, w) > 960:
        im = cv2.resize(im, None, fx=960 / max(h, w), fy=960 / max(h, w), interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
    gray, rgb = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    objects, faces = _load_detectors()
    frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    found = [(d.categories[0].category_name, d.bounding_box) for d in objects.detect(frame).detections]
    people = [b for n, b in found if n == "person"]
    face = [(_pct([d.bounding_box], w, h), _inside(d.bounding_box, people)) for d in faces.detect(frame).detections]
    m = re.search(r"_(\d+)s(?:_yaw(\d+))?$", path.stem)
    return {
        "name": path.name, "sec": int(m[1]) if m else "", "yaw": m[2] or "" if m else "",   # photos have no time
        "luma": round(float(gray.mean()), 1), "contrast": round(float(gray.std()), 1),
        "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
        "blur_effect": round(blur_effect(gray), 3),
        "person_pct": _pct(people, w, h),
        "face_pct": max((size for size, _ in face), default=0.0),
        "face_on_person_pct": max((size for size, share in face if share >= 0.5), default=0.0),
        "close_up_pct": _pct([b for n, b in found if n in CLOSE_UPS], w, h),
        "edge_pct": round(float((cv2.Canny(gray, 50, 150) > 0).mean()) * 100, 2),
        "phash": str(imagehash.phash(Image.fromarray(rgb))),
    }


def decide(df, f):
    """Return a Series of rejection reasons; an empty string means keep. `f` is the filter config."""
    reason = df["name"].map(lambda _: "")

    def reject(mask, why):
        reason[(reason == "") & mask] = why
    reject((df["luma"] < f["black_max_luma"]) | (df["contrast"] < f["flat_max_contrast"]), "blank")
    # BlazeFace also fires on pillars and lamps. The switch counts a face only if it lies on a detected person.
    reject(df["face_on_person_pct" if f["face_needs_person"] else "face_pct"] > f["max_face_pct"], "face")
    reject(df["person_pct"] > f["max_person_pct"], "people")
    reject(df["close_up_pct"] > f["max_close_up_pct"], "close_up")
    reject(df["edge_pct"] < f["min_edge_pct"], "no_detail")
    # A low Laplacian alone would also hit plain, sharp corridors, so both measures must agree.
    limit = df["sharpness"].quantile(f["blur_percentile"] / 100)
    reject((df["sharpness"] < limit) & (df["blur_effect"] > f["blur_effect_max"]), "blur")
    # Near-duplicates: compare with the last kept frame of the same view, and keep the sharper one.
    for _, g in df[reason == ""].groupby("yaw"):
        last = None
        for i, row in g.sort_values("sec").iterrows():
            h = imagehash.hex_to_hash(row["phash"])
            if last is None or h - last[1] > f["phash_max_distance"]:
                last = (i, h)
            elif row["sharpness"] > df.at[last[0], "sharpness"]:
                reason[last[0]] = "duplicate"
                last = (i, h)
            else:
                reason[i] = "duplicate"
    return reason
