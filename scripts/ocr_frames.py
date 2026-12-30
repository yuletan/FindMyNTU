"""Run OCR on every sampled frame, kept and rejected. Finished videos are skipped.

python -X utf8 scripts/ocr_frames.py [video ids]   (default: the dry-run videos)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT, load_config  # noqa: E402
from pipeline.extract import sampled_dir  # noqa: E402
from pipeline.ocr import read_text  # noqa: E402


def main(ids):
    with ProcessPoolExecutor(6) as pool:
        for vid in ids or load_config()["dry_run_videos"]:
            out = ROOT / "data" / "work" / f"{vid}_ocr.csv"
            if out.exists():
                continue
            t = time.time()
            rows = list(pool.map(read_text, sorted(sampled_dir(vid).glob("*.jpg")), chunksize=8))
            pd.DataFrame(rows, columns=["name", "ocr"]).to_csv(out, index=False)
            print(f"{vid}: {len(rows)} frames in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
