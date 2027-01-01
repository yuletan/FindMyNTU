"""Two measurements the photo labels need: what kind of picture each image is, and how blurred or crowded it is.

  python -X utf8 scripts/measure_photos.py

Run scripts/embed_images.py first. Writes data/work/kinds.csv (all images) and data/work/photos_measures.csv
(photos only; kept if it already covers every photo).
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT

WORK = ROOT / "data/work"
KINDS = {
    "place": ["a photo of a building exterior", "a photo of a room interior", "a photo of a canteen with tables and chairs", "a photo of a shop front with a signboard", "a photo of a corridor or lobby", "a photo of a food stall counter", "a photo of a garden, park or lake", "a photo of a road or bus stop", "an aerial photo of a campus", "a photo of a lecture theatre", "a photo of a gym or sports hall", "a photo of a staircase", "a photo of a campus at night", "a photo of a bedroom"],
    "food": ["a close-up photo of a plate of food", "a photo of a bowl of noodles or rice", "a photo of a drink in a cup", "a photo of a dessert", "a photo of food on a tray", "a photo of a pizza or burger"],
    "text": ["a photo of a menu", "a poster or advertisement", "a screenshot of a website or app", "a photo of a receipt or document", "a logo", "a photo of a notice or sign with text"],
    "person": ["a selfie", "a portrait of a person", "a group photo of people posing", "a photo of people at an event"],
    "object": ["a photo of a product", "a close-up photo of an object", "a photo of an animal", "a close-up photo of a flower", "a photo of a skateboard or scooter"],
}


def kinds():
    import open_clip
    import torch
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16-SigLIP", pretrained="webli")
    tok = open_clip.get_tokenizer("ViT-B-16-SigLIP")
    names = [(k, text) for k, v in KINDS.items() for text in v]
    with torch.inference_mode():
        t = torch.nn.functional.normalize(model.eval().encode_text(tok([n[1] for n in names])), dim=1).numpy()
        scale = float(model.logit_scale.exp())
    z = np.load(WORK / "emb_kind.npz")
    s = z["vecs"].astype(np.float32) @ t.T * scale
    p = np.exp(s - s.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    df = pd.DataFrame({"file": z["paths"]})
    for k in KINDS:
        df["p_" + k] = p[:, [i for i, n in enumerate(names) if n[0] == k]].sum(1).round(4)
    df["best"] = [names[i][1] for i in s.argmax(1)]
    df["kind"] = df[["p_" + k for k in KINDS]].idxmax(axis=1).str[2:]
    df.to_csv(WORK / "kinds.csv", index=False)


def measures():
    from pipeline.filtering import measure
    out = WORK / "photos_measures.csv"
    files = pd.read_csv(ROOT / "outputs/private_photo_dataset_photos.csv", encoding="utf-8-sig")["file"]
    if out.exists() and set(files) <= set(pd.read_csv(out)["file"]):
        return
    pd.DataFrame([{"file": f, **measure(ROOT / f)} for f in files]).to_csv(out, index=False)


if __name__ == "__main__":
    kinds()
    measures()
