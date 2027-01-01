"""Store the vectors of the small squares of every reference photo, for the second look (v2.1). About 2.3 GB, local only.

  python -X utf8 scripts/embed_squares.py      run again after the labels change; photos already done are reused
"""
from pathlib import Path
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT  # noqa: E402
from pipeline.details import LENGTH, PATHS, SQUARES, VECTORS, squares  # noqa: E402
from pipeline.matching import WORK, load_model, pixels_for_model  # noqa: E402


def main():
    d = pd.read_csv(WORK / "training_manifest.csv", dtype=str, keep_default_na=False)
    paths = list(d[d["use"] == "train"]["image_path"])
    old = {str(p): i for i, p in enumerate(np.load(PATHS))} if VECTORS.exists() else {}
    if all(p in old for p in paths):
        print(f"Nothing to do: {len(paths)} photos are ready.")
        return
    before = np.load(VECTORS, mmap_mode="r") if old else None
    new = VECTORS.with_suffix(".new.npy")
    out = np.lib.format.open_memmap(new, "w+", np.float16, (len(paths), SQUARES, LENGTH))
    todo = []
    for i, p in enumerate(paths):
        if p in old:
            out[i] = before[old[p]]
        else:
            todo.append(i)
    print(f"{len(paths) - len(todo)} reused, {len(todo)} to do", flush=True)
    model = load_model() if todo else None
    for n in range(0, len(todo), 16):
        part = todo[n:n + 16]
        x = torch.from_numpy(np.stack([pixels_for_model(cv2.imread(str(ROOT / paths[i]))) for i in part]))
        out[part] = squares(model, x)[1]
        if n % 320 == 0:
            print(f"{n}/{len(todo)}", flush=True)
    out.flush()
    del out, before
    os.replace(new, VECTORS)
    np.save(PATHS, np.array(paths))
    print(f"{len(paths)} photos are ready.")


if __name__ == "__main__":
    main()
