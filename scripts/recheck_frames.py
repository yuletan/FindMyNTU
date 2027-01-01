"""Compare the video frame labels with the private photos. Reports only; no label is changed.

  python -X utf8 scripts/recheck_frames.py

Run scripts/label_photos.py first. Reads its photo_manifest.csv and data/work/emb_place.npz.
Writes data/work/recheck_segments.csv and prints how often a photo match of a given strength is right.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import manifest
from pipeline.common import ROOT, load_config, load_places

WORK = ROOT / "data/work"


def main():
    cfg, places = load_config(), load_places()
    z = np.load(WORK / "emb_place.npz")
    at = {str(p): i for i, p in enumerate(z["paths"])}
    vecs = z["vecs"].astype(np.float32)
    photos = pd.read_csv(WORK / "photo_manifest.csv", dtype=str, keep_default_na=False)
    photos = photos[photos["use"].isin(["train", "holdout"])].reset_index(drop=True)
    P = vecs[[at[f] for f in photos["file"]]]
    place, group = photos["place_id"].to_numpy(), photos["group"].to_numpy()

    def related(a, b):
        up = lambda p: places[p]["parent"] if p in places else None
        return a == b or up(a) == b or up(b) == a

    # How far to trust a match: each photo against photos of other groups (other days, other scenes).
    sims = P @ P.T
    sims[group[:, None] == group[None, :]] = -1
    best = sims.argmax(1)
    top = sims[np.arange(len(P)), best]
    right = np.array([related(place[i], place[j]) for i, j in enumerate(best)])
    print("photo against photo: similarity at least, photos, share with the right place or its parent")
    for t in (0, .2, .3, .35, .4, .45, .5, .6):
        m = top >= t
        print(f"  {t:.2f} {m.sum():5d} {right[m].mean():.3f}")

    frames = manifest.load(ROOT / cfg["paths"]["manifest_all"])
    S = vecs[[at[f] for f in frames["frame_path"]]] @ P.T
    frames["hit"], frames["sim"] = S.argmax(1), S.max(1)
    out = []
    for seg, g in frames.groupby("segment_id"):
        k = g["sim"].idxmax()
        row = {"segment_id": seg, "start": g["timestamp_sec"].astype(float).min(),
               "end": g["timestamp_sec"].astype(float).max(), "frames": len(g), "place_id": g["place_id"].iloc[0],
               "zone": g["zone"].iloc[0], "sources": "+".join(sorted(set(g["label_source"]))),
               "best_sim": round(float(g["sim"].max()), 3), "best_place": place[g.loc[k, "hit"]],
               "best_zone": photos["zone"][g.loc[k, "hit"]], "best_photo": photos["ref"][g.loc[k, "hit"]],
               "best_photo_file": photos["file"][g.loc[k, "hit"]], "best_frame": g.loc[k, "frame_path"]}
        strong = g.sort_values("sim", ascending=False).head(max(3, len(g) // 4))
        votes = pd.Series(place[strong["hit"]]).value_counts()
        row["votes"] = " ".join(f"{p}:{c}" for p, c in votes.head(3).items())
        row["related"] = row["place_id"] != "unknown" and related(row["place_id"], row["best_place"])
        out.append(row)
    out = pd.DataFrame(out).sort_values("best_sim", ascending=False)
    out.to_csv(WORK / "recheck_segments.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"\n{len(out)} segments written to {WORK / 'recheck_segments.csv'}")


if __name__ == "__main__":
    main()
