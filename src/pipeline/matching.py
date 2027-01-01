"""Find the NTU place in a photo: compare it with the labelled images and decide how sure the answer is."""
import cv2
import numpy as np
import pandas as pd

from .common import ROOT, load_places

MEGALOC = "gmberton/MegaLoc"
WORK = ROOT / "data" / "work"
CONFIDENT, NOT_SURE, NOT_NTU = "confident", "not_sure", "not_ntu"


def pixels(im, size, mean, std):
    """BGR image -> normalised RGB array, channels first."""
    im = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA)
    return ((im.astype(np.float32) / 255 - np.float32(mean)) / np.float32(std)).astype(np.float32).transpose(2, 0, 1)


def pixels_for_model(im):
    return pixels(im, 322, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def load_model():
    import torch
    return torch.hub.load(MEGALOC, "get_trained_model", trust_repo=True).eval()


def describe(model, images):
    """BGR images -> one unit vector each."""
    import torch
    x = np.stack([pixels_for_model(im) for im in images])
    with torch.inference_mode():
        return torch.nn.functional.normalize(model(torch.from_numpy(x)), dim=1).numpy()


def verdict(scores, cfg):
    """scores: best similarity per place, highest first."""
    if scores[0] < cfg["not_ntu_below"]:
        return NOT_NTU
    lead = scores[0] - scores[1] if len(scores) > 1 else scores[0]
    return CONFIDENT if scores[0] >= cfg["confident_min"] and lead >= cfg["confident_lead"] else NOT_SURE


class Matcher:
    """Reference = the `train` rows of training_manifest.csv."""

    def __init__(self):
        df = pd.read_csv(WORK / "training_manifest.csv", dtype=str, keep_default_na=False)
        self.ref = df[df["use"] == "train"].reset_index(drop=True)
        self.held = df[df["use"].isin(["holdout", "test"]) & df["place_id"].isin(set(self.ref["place_id"]))]
        z = np.load(WORK / "emb_place.npz")
        self.vecs, self.at = z["vecs"].astype(np.float32), {str(p): i for i, p in enumerate(z["paths"])}
        self.R = self.vectors(self.ref["image_path"])
        self.place = self.ref["place_id"].to_numpy()
        self.places = load_places()

    def vectors(self, paths):
        return self.vecs[[self.at[p] for p in paths]]

    def top(self, vec, places=3, photos=3):
        """[(place_id, score, [(reference row, similarity), ...])], best place first. Score = best similarity."""
        sim = self.R @ vec
        found = {}
        for i in np.argsort(-sim):
            hits = found.setdefault(self.place[i], []) if self.place[i] in found or len(found) < places else None
            if hits is not None and len(hits) < photos:
                hits.append((int(i), float(sim[i])))
        return [(p, h[0][1], h) for p, h in found.items()]
