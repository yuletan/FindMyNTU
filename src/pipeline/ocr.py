"""Read the text in a frame. The result says what is written, not whether the sign means `here` or `direction`."""
import json

import cv2

MAX_SIDE = 1920
_engine = None


def read_image(im, threads=4, max_side=MAX_SIDE):
    """BGR image -> [[text, score, left, top, right, bottom], ...]; boxes are shares of the image."""
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR
        _engine = RapidOCR(params={"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": threads})
    if max(im.shape[:2]) > max_side:
        s = max_side / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    out = _engine(im)
    items = []
    for text, score, box in zip(out.txts or [], out.scores or [], out.boxes if out.boxes is not None else []):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        items.append([text, round(float(score), 2), *(round(float(v), 3) for v in
                                                      (min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h))])
    return items


def read_text(path):
    """Return (file name, JSON list of read_image items). For worker processes."""
    cv2.setNumThreads(1)
    return path.name, json.dumps(read_image(cv2.imread(str(path)), threads=2), ensure_ascii=False)
