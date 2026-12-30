"""Extract, measure and filter frames. Rerunning skips finished work.

python -X utf8 scripts/filter_frames.py [video ids]   (default: the dry-run videos)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT, load_config, load_videos  # noqa: E402
from pipeline.extract import extract, sampled_dir  # noqa: E402
from pipeline.filtering import decide, measure  # noqa: E402

WORK = ROOT / "data" / "work"


def main(ids):
    cfg, videos = load_config(), load_videos()
    WORK.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        for vid in ids or cfg["dry_run_videos"]:
            t = time.time()
            extract(videos[vid], sampled_dir(vid))
            cache = WORK / f"{vid}_measures.csv"
            if not cache.exists():
                rows = list(pool.map(measure, sorted(sampled_dir(vid).glob("*.jpg")), chunksize=16))
                pd.DataFrame(rows).to_csv(cache, index=False)
            df = pd.read_csv(cache, dtype={"yaw": str, "phash": str}, keep_default_na=False)
            df["reason"] = decide(df, cfg["filter"])
            df.to_csv(WORK / f"{vid}_decisions.csv", index=False)
            kept = (df["reason"] == "").sum()
            print(f"{vid}: {len(df)} sampled, {kept} kept ({kept / len(df):.0%}), "
                  f"{df.loc[df['reason'] != '', 'reason'].value_counts().to_dict()}, {time.time() - t:.0f}s",
                  flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
