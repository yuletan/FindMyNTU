"""Read the text in a frame. The result says what is written, not whether the sign means `here` or `direction`."""
import json

import cv2

_engine = None


def read_text(path):
    """Return (file name, JSON list of [text, score, left, top, right, bottom]); boxes are shares of the frame."""
    global _engine
    if _engine is None:
        cv2.setNumThreads(1)
        from rapidocr import RapidOCR
        _engine = RapidOCR(params={"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": 2})
    im = cv2.imread(str(path))
    if max(im.shape[:2]) > 1920:
        s = 1920 / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    out = _engine(im)
    items = []
    for text, score, box in zip(out.txts or [], out.scores or [], out.boxes if out.boxes is not None else []):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        items.append([text, round(float(score), 2), *(round(float(v), 3) for v in
                                                      (min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h))])
    return path.name, json.dumps(items, ensure_ascii=False)
