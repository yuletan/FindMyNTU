"""Label the private photos from labels/private_photos.yaml and join them with the video frames.

  python -X utf8 scripts/label_photos.py

Needs data/work/photos_measures.csv, kinds.csv and emb_place.npz. Writes (nothing here goes to git until
the user decides, the file names hold Google photo ids):
  data/work/photo_manifest.csv      every photo, with its label or the reason it is out
  data/work/training_manifest.csv   photos and frames in one list, `use` says what each is for:
      train, holdout (photos kept back), test (video 17), review (a guess to confirm), unlabelled
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import manifest, photos as ph
from pipeline.common import ROOT, load_config, load_places

WORK = ROOT / "data/work"
COLS = ["image_path", "origin", "place_id", "zone", "parent", "label_source", "label_confidence", "use", "group"]


def main():
    cfg, places = load_config(), load_places()
    pc = cfg["photos"]
    doc = yaml.safe_load((ROOT / "labels/private_photos.yaml").read_text(encoding="utf-8"))
    exc = ph.exceptions(doc)
    folders = {str(k): v for k, v in doc["folders"].items()}
    frames = manifest.load(ROOT / cfg["paths"]["manifest"])
    z = np.load(WORK / "emb_place.npz")
    at = {str(p): i for i, p in enumerate(z["paths"])}
    vecs = z["vecs"].astype(np.float32)

    df = pd.read_csv(ROOT / "outputs/private_photo_dataset_photos.csv", dtype=str, encoding="utf-8-sig",
                     keep_default_na=False)[["rank", "place_name", "photo_index", "file", "posted_date"]]
    n = len(df)
    df = df.merge(pd.read_csv(WORK / "kinds.csv")[["file", "p_place"]], on="file").merge(
        pd.read_csv(WORK / "photos_measures.csv").drop(columns=["name", "sec", "yaw"]), on="file")
    assert len(df) == n and df["file"].isin(at).all(), "measures or embeddings are missing for some photos"
    df["ref"] = df["rank"] + "." + df["photo_index"]
    df["exception"] = [exc.get(r, ("", ""))[0] for r in df["ref"]]
    df["reject_reason"] = [ph.reject_reason(r, r["exception"], cfg) for _, r in df.iterrows()]
    df["folder_label"] = df["rank"].map(folders)
    df["moved"] = ~df["exception"].isin(["", "keep", "skip"])
    df["label"] = df["exception"].where(df["moved"], df["folder_label"])
    df[["place_id", "zone"]] = [ph.split_label(v, places) for v in df["label"]]
    df["label_source"] = "folder"
    df["confirmed"] = df["ref"].isin(ph.confirmed(doc))
    df.loc[df["confirmed"], "label_source"] = "human"

    # A photo moved by eye needs a second opinion: its nearest labelled image must show the same place.
    trusted = df[(df["reject_reason"] == "") & (~df["moved"] | df["confirmed"]) & (df["place_id"] != ph.UNKNOWN)]
    known = frames[frames["place_id"] != ph.UNKNOWN]
    ref_paths = [*trusted["file"], *known["frame_path"]]
    ref_place = np.array([*trusted["place_id"], *known["place_id"]])
    ref_vecs = vecs[[at[p] for p in ref_paths]]
    df["match_place"], df["match_sim"], df["match_file"] = "", 0.0, ""
    own = {p: i for i, p in enumerate(ref_paths)}
    for i, f in df["file"].items():
        sims = ref_vecs @ vecs[at[f]]
        if f in own:
            sims[own[f]] = -1
        j = int(sims.argmax())
        df.loc[i, ["match_place", "match_sim", "match_file"]] = [ref_place[j], round(float(sims[j]), 3), ref_paths[j]]
    guess = df["moved"] & ~df["confirmed"] & (df["place_id"] != ph.UNKNOWN)
    agree = df["match_place"] == df["place_id"]
    df["suggested"] = df["label"].where(guess, "")
    df.loc[guess, "label_source"] = "guess"
    df.loc[guess & ~agree, ["place_id", "zone"]] = [ph.UNKNOWN, ""]
    df["label_confidence"] = df["label_source"].map(manifest.CONFIDENCE)

    ok = df[df["reject_reason"] == ""].copy()
    keys = [(r, d) if d else None for r, d in zip(ok["rank"], ok["posted_date"])]
    ok["group"] = [f"p{g}" for g in ph.groups(vecs[[at[f] for f in ok["file"]]], keys, pc["same_scene_min"])]
    ok["use"] = "train"
    fixed = (ok["label_source"] == "folder") & (ok["place_id"] != ph.UNKNOWN)
    held = ph.holdout(ok[fixed], pc["holdout_share"], pc["holdout_min_groups"])
    ok.loc[held.index[held], "use"] = "holdout"
    ok.loc[ok["label_source"] == "guess", "use"] = "review"
    ok.loc[ok["place_id"] == ph.UNKNOWN, "use"] = "unlabelled"
    df = df.join(ok[["group", "use"]])
    df["use"] = df["use"].fillna("rejected")
    df.to_csv(WORK / "photo_manifest.csv", index=False, encoding="utf-8", lineterminator="\n")

    ok["image_path"], ok["origin"] = ok["file"], "photo_" + ok["rank"]
    fr = frames.copy()
    fr["image_path"], fr["origin"], fr["group"] = fr["frame_path"], "video_" + fr["video_id"], fr["segment_id"]
    fr["use"] = fr["split"].where(fr["split"] == "test", "train")
    fr.loc[(fr["label_source"] == "guess"), "use"] = "review"
    fr.loc[fr["place_id"] == ph.UNKNOWN, "use"] = "unlabelled"
    both = pd.concat([ok, fr])
    both["parent"] = both["place_id"].map(lambda p: (places[p]["parent"] or "") if p in places else "")
    both[COLS].to_csv(WORK / "training_manifest.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(df["reject_reason"].replace("", "kept").value_counts().to_string(), "\n")
    print(pd.crosstab(both["origin"].str[:5], both["use"]).to_string())


if __name__ == "__main__":
    main()
