"""Gate 1: counts, kept share, random contact sheets, and what other hash distances would do."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.checks import share_outside  # noqa: E402
from pipeline.common import ROOT, load_config  # noqa: E402
from pipeline.extract import sampled_dir  # noqa: E402
from pipeline.filtering import decide  # noqa: E402
from pipeline.sheets import contact_sheet  # noqa: E402

SEED = 1


def main():
    cfg = load_config()
    f, checks = cfg["filter"], cfg["checks"]
    frames = {v: pd.read_csv(ROOT / f"data/work/{v}_decisions.csv", dtype={"yaw": str, "phash": str},
                             keep_default_na=False).assign(video=v) for v in cfg["dry_run_videos"]}
    df = pd.concat(frames.values(), ignore_index=True)
    out = ["GATE 1: filtering, dry run", "", "Rejection reasons (frames), kept is the empty reason:"]
    table = pd.crosstab(df["video"], df["reason"].replace("", "KEPT"), margins=True, margins_name="total")
    out += [table.to_string(), "", "Kept share check:"]
    for v, d in frames.items():
        share = (d["reason"] == "").mean()
        bad = share_outside(f"video {v} kept share", share, checks["kept_share_min"], checks["kept_share_max"])
        out.append(f"  {v}: {share:.0%}  {'INVESTIGATE' if bad else 'ok'}")
    out += ["", f"Frames kept at other hash distances (current value: {f['phash_max_distance']}):"]
    grid = {t: {v: (decide(d, {**f, 'phash_max_distance': t}) == "").sum() for v, d in frames.items()}
            for t in (8, 12, 16, 18, 20, 22)}
    out.append(pd.DataFrame(grid).T.to_string())
    proposed = {**f, "phash_max_distance": 18, "face_needs_person": True}
    out += ["", "PROPOSED, not applied: phash_max_distance 18 and face_needs_person true:"]
    for v, d in frames.items():
        r = decide(d, proposed)
        out.append(f"  {v}: kept {(r == '').sum()} of {len(d)} ({(r == '').mean():.0%}), "
                   f"face rejects {(d['reason'] == 'face').sum()} -> {(r == 'face').sum()}")
    notes = ROOT / cfg["paths"]["reports"] / "gate1_review_notes.txt"
    if notes.exists():
        out += ["", notes.read_text(encoding="utf-8").rstrip()]
    text = "\n".join(out) + "\n"
    print(text)
    path = ROOT / cfg["paths"]["reports"] / "gate1_filtering.txt"
    path.write_text(text, encoding="utf-8", newline="\n")

    sheets = ROOT / cfg["paths"]["contact_sheets"]

    def sheet(d, name):
        d = d.sample(min(50, len(d)), random_state=SEED).sort_values(["video", "sec"])
        for part in range(0, len(d), 25):
            contact_sheet([(sampled_dir(r.video) / getattr(r, "name_"), f"{r.video} {r.sec}s {r.yaw} {r.reason or 'kept'}")
                           for r in d.iloc[part:part + 25].rename(columns={"name": "name_"}).itertuples()],
                          sheets / f"gate1_{name}_{part // 25 + 1}.jpg")
    sheet(df[df["reason"] == ""], "kept")
    sheet(df[df["reason"] != ""], "rejected")
    sheet(df[~df["reason"].isin(["", "duplicate"])], "rejected_not_duplicate")
    for v, d in frames.items():
        sheet(d[d["reason"] == ""].assign(video=v), f"kept_v{v}")


if __name__ == "__main__":
    main()
