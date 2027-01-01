"""The manifest is the source of truth. Human-verified labels are never overwritten."""
from datetime import datetime
import os
from pathlib import Path
import shutil

import pandas as pd

COLUMNS = [
    "frame_path", "video_id", "source_url", "upload_date", "timestamp_sec", "yaw", "segment_id",
    "place_id", "zone", "level", "quality_tier", "sign_type", "ocr_text", "sharpness_score",
    "person_coverage_pct", "label_source", "label_confidence", "human_verified",
    "visual_description", "is_hero_candidate", "phash", "split", "pipeline_version",
    "reject_reason",  # empty = passed the filter. Rejected frames are labelled too, so they can be compared later
]
LABEL_COLUMNS = ["place_id", "zone", "level", "label_source", "label_confidence", "human_verified"]
CONFIDENCE = {"human": "high", "sign": "high", "chapter": "medium", "narration": "medium",
              "propagated": "medium", "folder": "medium", "guess": "low"}


def load(path):
    """Everything is read as text, so video ids keep their leading zero."""
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS, dtype=str)
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def _verified(df):
    return df["human_verified"].astype(str).str.lower() == "true"


def merge(old, new):
    """Add or replace rows by frame_path. Verified rows keep their labels, and are never dropped."""
    new = new.reindex(columns=COLUMNS, fill_value="").astype(str).set_index("frame_path")
    old = old.reindex(columns=COLUMNS, fill_value="").astype(str).set_index("frame_path")
    if new.index.has_duplicates:
        raise ValueError("duplicate frame_path in new rows")
    keep = old.index[_verified(old)].intersection(new.index)
    new.loc[keep, LABEL_COLUMNS] = old.loc[keep, LABEL_COLUMNS]
    out = pd.concat([old.loc[~old.index.isin(new.index)], new])
    return out.sort_index().reset_index()[COLUMNS]


def save(df, path):
    """Write atomically so a crash cannot leave half a manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df[COLUMNS].to_csv(tmp, index=False, encoding="utf-8", lineterminator="\n")
    os.replace(tmp, path)


def backup(path, backup_dir):
    """Copy the manifest to a timestamped file. Call before any bulk relabel."""
    if not Path(path).exists():
        return None
    Path(backup_dir).mkdir(parents=True, exist_ok=True)
    dest = Path(backup_dir) / f"manifest_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    shutil.copy2(path, dest)
    return dest
