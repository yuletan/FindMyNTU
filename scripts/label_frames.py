"""Apply labels/NN.yaml to every sampled frame, kept and rejected, and write both manifests.

python -X utf8 scripts/label_frames.py

outputs/metadata_manifest.csv       kept frames only
outputs/metadata_manifest_all.csv   kept and rejected frames (reject_reason says why)
outputs/segments.csv                one row per segment, for review
The dataset folders and segment strips are rebuilt under data/ and stay local.
"""
import os
from pathlib import Path
import shutil
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import manifest  # noqa: E402
from pipeline.common import ROOT, load_config, load_places, load_videos  # noqa: E402
from pipeline.extract import sampled_dir  # noqa: E402
from pipeline.labelling import _span, label_frame, load_timeline, problems  # noqa: E402
from pipeline.sheets import contact_sheet  # noqa: E402

CFG = load_config()
PATHS = {k: ROOT / v for k, v in CFG["paths"].items()}


def link(src, dst):
    """Hard link: the copy takes no extra disk space."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.link(src, dst)


def video_rows(vid, video, timeline):
    d = pd.read_csv(ROOT / "data" / "work" / f"{vid}_decisions.csv", dtype={"yaw": str, "phash": str},
                    keep_default_na=False)
    segments = [(f"{vid}_s{i:03d}", s) for i, s in enumerate(timeline["segments"], 1)]
    rows = []
    for f in d.itertuples():
        sid, seg = next(x for x in segments if x[1]["t"][0] <= f.sec <= x[1]["t"][1])
        folder = CFG["paths"]["rejected" if f.reason else "frames"]
        rows.append({
            "frame_path": f"{folder}/{vid}/{f.name}", "video_id": vid, "source_url": video["source_url"],
            "upload_date": video["upload_date"], "timestamp_sec": f.sec, "yaw": f.yaw,
            **label_frame(f.sec, f.reason, seg, sid, timeline, CFG["labelling"], f.yaw),
            "sharpness_score": f.sharpness, "person_coverage_pct": f.person_pct, "human_verified": False,
            "phash": f.phash, "split": "test" if vid in CFG["test_videos"] else "train",
            "pipeline_version": CFG["pipeline_version"], "reject_reason": f.reason})
    df = pd.DataFrame(rows)
    ok = (df["reject_reason"] == "") & (df["place_id"] != "unknown") & (df["person_coverage_pct"] < 2)
    rank = df[ok].groupby("place_id")["sharpness_score"].rank(ascending=False, method="first")
    df["is_hero_candidate"] = df.index.isin(rank[rank <= 5].index)
    return df


def segment_rows(vid, timeline, df):
    out = []
    for i, s in enumerate(timeline["segments"], 1):
        sid = f"{vid}_s{i:03d}"
        g = df[df["segment_id"] == sid]
        out.append(dict(
            segment_id=sid, video_id=vid, start_sec=s["t"][0], end_sec=s["t"][1], place_id=s["place"],
            zone=s.get("zone", ""), level=s.get("level", ""), suggested_place_id=s.get("suggest", ""),
            sources="+".join(sorted(set(g["label_source"]) - {""})), anchor_count=len(s["why"]),
            evidence="; ".join(f"{'-'.join(str(x) for x in dict.fromkeys(_span(w)))}s {k}: {t}" for w, k, t in s["why"]),
            level_evidence=s.get("level_why", ""), note=s.get("note", ""), visual_description=s["see"],
            frames_kept=(g["reject_reason"] == "").sum(), frames_rejected=(g["reject_reason"] != "").sum()))
    return out


def rebuild_view(df, folder):
    """The folders are only a view of a manifest. Labels are fixed in the manifest or in labels/, never here."""
    shutil.rmtree(folder, ignore_errors=True)
    for r in df.itertuples():
        sub = "_unsure_needs_review" if r.place_id == "unknown" else \
            f"{r.place_id}/{r.zone or '_no_zone'}/{r.quality_tier}"
        link(ROOT / r.frame_path, folder / sub / Path(r.frame_path).name)


def strips(segs, df):
    out = PATHS["contact_sheets"] / "segments"
    shutil.rmtree(out, ignore_errors=True)
    for s in segs.itertuples():
        g = df[df["segment_id"] == s.segment_id].sort_values(["timestamp_sec", "yaw"])
        pick = g.iloc[sorted({round(i * (len(g) - 1) / 7) for i in range(8)})]
        contact_sheet([(ROOT / r.frame_path, f"{r.timestamp_sec}s {r.yaw} {r.reject_reason and 'rejected: ' + r.reject_reason}")
                       for r in pick.itertuples()], out / f"{s.segment_id}_{s.place_id}.jpg", cols=4)


def main():
    places, videos = load_places(), load_videos()
    frames, segs = [], []
    for vid in CFG["dry_run_videos"]:
        timeline = load_timeline(vid)
        df = video_rows_checked(vid, videos[vid], timeline, places)
        for folder in ("frames", "rejected"):          # links only, the originals stay in data/sampled
            shutil.rmtree(PATHS[folder] / vid, ignore_errors=True)
        for r in df.itertuples():
            link(sampled_dir(vid) / Path(r.frame_path).name, ROOT / r.frame_path)
        frames.append(df)
        segs += segment_rows(vid, timeline, df)
    new = pd.concat(frames, ignore_index=True)
    segs = pd.DataFrame(segs)

    # A label verified by a person in either file wins over the new one.
    for key in ("manifest", "manifest_all"):
        manifest.backup(PATHS[key], ROOT / "data" / "manifest_backups")
    both = new
    for key in ("manifest_all", "manifest"):
        old = manifest.load(PATHS[key])
        stale = old["video_id"].isin(new["video_id"]) & (old["human_verified"].str.lower() != "true")
        both = manifest.merge(old[~stale], both)
    kept = both[both["reject_reason"] == ""]
    manifest.save(both, PATHS["manifest_all"])
    manifest.save(kept, PATHS["manifest"])
    segs.to_csv(PATHS["segments"], index=False, encoding="utf-8", lineterminator="\n")

    rebuild_view(kept, PATHS["dataset"])
    rebuild_view(both, PATHS["dataset_all"])
    strips(segs, new)
    print(f"{len(both)} frames labelled, {len(kept)} of them kept; {len(segs)} segments")


def video_rows_checked(vid, video, timeline, places):
    last = pd.read_csv(ROOT / "data" / "work" / f"{vid}_decisions.csv", usecols=["sec"])["sec"].max()
    if bad := problems(vid, timeline, places, CFG["labelling"], last):
        sys.exit("Nothing written. Fix the timeline:\n" + "\n".join(bad))
    return video_rows(vid, video, timeline)


if __name__ == "__main__":
    main()
