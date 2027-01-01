"""Pack the training images for the Kaggle notebooks.

  python -X utf8 scripts/pack_for_kaggle.py        writes data/kaggle/findmyntu_train.zip
  python -X utf8 scripts/pack_for_kaggle.py --all  writes data/kaggle/findmyntu_train_all.zip

The default pack has only `train` rows. Held-back photos, video 17 and the non-NTU test photos stay on this computer,
so the trained model cannot have seen them. `--all` adds the held-back, video-17 test and review photos, plus both
non-NTU splits; the `use` column keeps them apart for calibration and evaluation. Images get number names and lose
their metadata, but they are still other people's photos: upload the zip as a PRIVATE Kaggle dataset only.
"""
from pathlib import Path
import argparse
import io
import sys
import zipfile

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT  # noqa: E402
from pipeline.matching import WORK, load_model  # noqa: E402

OUT = ROOT / "data" / "kaggle" / "findmyntu_train.zip"
OUT_ALL = ROOT / "data" / "kaggle" / "findmyntu_train_all.zip"
SHORT_SIDE = 448      # the network sees 322; the rest is room for random crops
NTU_USES = ["train", "holdout", "test", "review"]


def small_jpeg(path):
    im = cv2.imread(str(ROOT / path))
    s = SHORT_SIDE / min(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def photos(folder):
    return [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "data/non_ntu" / folder).glob("*/*.jpg"))]


def fixed_split_clash(d):
    train = d[d["use"] == "train"]
    tested = d[d["use"].isin(["holdout", "test"])]
    return set(train["group"]) & set(tested["group"]) or set(train["image_path"]) & set(tested["image_path"])


def main():
    import torch
    from safetensors.torch import save

    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="include holdout, test and review runs and both non-NTU splits")
    args = parser.parse_args()
    out = OUT_ALL if args.all else OUT

    d = pd.read_csv(WORK / "training_manifest.csv", dtype=str, keep_default_na=False)
    if not args.all and fixed_split_clash(d):
        raise SystemExit("Some test photos share a scene with the training photos. Rebuild the training manifest first.")
    keep = d[d["use"].isin(NTU_USES)] if args.all else d[d["use"] == "train"]
    rows = [dict(path=p, place_id=place, group=g, use=use, kind="frame" if o.startswith("video") else "photo")
            for p, place, g, use, o in zip(keep["image_path"], keep["place_id"], keep["group"], keep["use"], keep["origin"])]
    other = [dict(path=p, place_id="", group=-1, use="choose", kind="non_ntu") for p in photos("choose")]
    if args.all:
        other += [dict(path=p, place_id="", group=-1, use="test", kind="non_ntu") for p in photos("test")]
    group = {g: i for i, g in enumerate(dict.fromkeys(r["group"] for r in rows))}
    for r in rows:
        r["group"] = group[r["group"]]
    rows += other

    model = load_model()
    code = Path(sys.modules[type(model).__module__].__file__)
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for i, r in enumerate(rows):
            r["file"] = f"images/{i:05d}.jpg"
            z.writestr(r["file"], small_jpeg(r.pop("path")))
        table = io.StringIO()
        columns = ["file", "place_id", "group", "kind", "use"]
        pd.DataFrame(rows)[columns].to_csv(table, index=False, lineterminator="\n")
        z.writestr("labels.csv", table.getvalue())
        z.writestr("megaloc_model.py", code.read_text(encoding="utf-8"))
        z.writestr("megaloc_LICENSE", (code.parent / "LICENSE").read_text(encoding="utf-8"))
        half = {k: v.to(torch.float16).contiguous() for k, v in model.state_dict().items()}
        z.writestr("megaloc_fp16.safetensors", save(half))
    counts = keep["use"].value_counts().reindex(NTU_USES, fill_value=0).to_dict()
    print(f"{out}: {len(keep)} NTU images of {keep['place_id'].nunique()} places {counts}, {len(other)} non-NTU photos, "
          f"{out.stat().st_size / 1e6:.0f} MB")
    if args.all:
        skipped = d[d["use"] == "unlabelled"]
        print(f"left out {len(skipped)} unlabelled rows whose place is unknown")


if __name__ == "__main__":
    main()
