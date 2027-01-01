"""How well can the labelled images place a photo they have not seen? No training: nearest neighbours in MegaLoc.

  python -X utf8 scripts/check_retrieval.py

Reference = `train` rows. Questions = held-back photos, and video 17. Run scripts/label_photos.py first.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT, load_places

WORK = ROOT / "data/work"


def main():
    places = load_places()
    z = np.load(WORK / "emb_place.npz")
    at = {str(p): i for i, p in enumerate(z["paths"])}
    vecs = z["vecs"].astype(np.float32)
    df = pd.read_csv(WORK / "training_manifest.csv", dtype=str, keep_default_na=False)
    ref = df[df["use"] == "train"]
    R, rp = vecs[[at[p] for p in ref["image_path"]]], ref["place_id"].to_numpy()
    up = lambda p: places[p]["parent"] if p in places else None
    near = lambda a, b: a == b or up(a) == b or up(b) == a or (up(a) is not None and up(a) == up(b))
    out = []
    for name in ("holdout", "test"):
        q = df[(df["use"] == name) & df["place_id"].isin(set(rp))]
        lost = ((df["use"] == name) & ~df["place_id"].isin(set(rp))).sum()
        S = vecs[[at[p] for p in q["image_path"]]] @ R.T
        first, sim = [], S.max(1)
        three = []
        for s in S:
            seen = list(dict.fromkeys(rp[np.argsort(-s)[:200]]))[:3]
            first.append(seen[0])
            three.append(seen)
        true = q["place_id"].to_numpy()
        exact = np.array([a == b for a, b in zip(first, true)])
        close = np.array([near(a, b) for a, b in zip(first, true)])
        top3 = np.array([t in s for t, s in zip(true, three)])
        print(f"{name}: {len(q)} images, {q['place_id'].nunique()} places ({lost} skipped, no training image)")
        print(f"  first answer right {exact.mean():.1%}, right or parent/sibling {close.mean():.1%}, in first three {top3.mean():.1%}")
        for t in (.2, .25, .3):
            m = sim >= t
            print(f"  answering only at similarity >= {t}: answers {m.mean():.0%}, right {exact[m].mean():.1%}")
        out.append(q.assign(answer=first, similarity=sim.round(3), right=exact, close=close))
    out = pd.concat(out)
    out.to_csv(WORK / "retrieval_check.csv", index=False, encoding="utf-8", lineterminator="\n")
    h = out[out["use"] == "holdout"]
    print("\nmost common wrong answers on held-back photos")
    print(h[~h["right"]].groupby(["place_id", "answer"]).size().sort_values(ascending=False).head(15).to_string())


if __name__ == "__main__":
    main()
