"""Describe every image, video frames and private photos, as vectors for matching. Rerunning skips finished images.

python -X utf8 scripts/embed_images.py

data/work/emb_place.npz   MegaLoc: two images of the same place get similar vectors
data/work/emb_kind.npz    SigLIP: what kind of picture it is (food, menu, person, room, building)
"""
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import manifest  # noqa: E402
from pipeline.common import ROOT, load_config  # noqa: E402
from pipeline.matching import load_model, pixels  # noqa: E402

WORK = ROOT / "data" / "work"
SIGLIP = ("ViT-B-16-SigLIP", "webli")
BATCH = 16


def image_paths():
    import pandas as pd
    cfg = load_config()["paths"]
    frames = manifest.load(ROOT / cfg["manifest_all"])["frame_path"]
    photos = pd.read_csv(ROOT / "outputs" / "private_photo_dataset_photos.csv", encoding="utf-8-sig")["file"]
    return [*photos, *frames]


def run(name, model, size, mean, std):
    out = WORK / f"emb_{name}.npz"
    done = dict(zip(*(lambda z: (z["paths"], z["vecs"]))(np.load(out)))) if out.exists() else {}
    todo = [p for p in image_paths() if p not in done]
    t = time.time()

    def save():
        np.savez(out, paths=np.array(list(done)), vecs=np.stack(list(done.values())))
    for i in range(0, len(todo), BATCH):
        part = todo[i:i + BATCH]
        with torch.inference_mode():
            v = model(torch.stack([torch.from_numpy(pixels(cv2.imread(str(ROOT / p)), size, mean, std)) for p in part]))
        v = torch.nn.functional.normalize(v, dim=1).numpy().astype(np.float16)
        done.update(zip(part, v))
        if i % (BATCH * 40) == 0:
            save()
            print(f"{name} {i + len(part)}/{len(todo)} {time.time() - t:.0f}s", flush=True)
    save()
    print(f"{name}: {len(done)} images", flush=True)


def main():
    import open_clip
    clip, _, _ = open_clip.create_model_and_transforms(SIGLIP[0], pretrained=SIGLIP[1])
    run("kind", clip.eval().encode_image, 224, [0.5] * 3, [0.5] * 3)
    run("place", load_model(), 322, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


if __name__ == "__main__":
    main()
