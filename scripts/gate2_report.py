"""Check both label sets and write outputs/reports/gate2_labelling.txt.

python -X utf8 scripts/gate2_report.py
"""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import checks, manifest  # noqa: E402
from pipeline.common import ROOT, load_config, load_places  # noqa: E402

CFG, PLACES = load_config(), load_places()
PATHS, C = CFG["paths"], CFG["checks"]


def pct(n, d):
    return f"{n} ({n / d:.0%})" if d else "0"


def main():
    kept, both = manifest.load(ROOT / PATHS["manifest"]), manifest.load(ROOT / PATHS["manifest_all"])
    segs = pd.read_csv(ROOT / PATHS["segments"], dtype=str, keep_default_na=False)
    rejected = both[both["reject_reason"] != ""]
    out = ["GATE 2: PLACE LABELS FOR THE FOUR DRY-RUN VIDEOS", "",
           f"{len(segs)} segments. Kept set: {len(kept)} frames. All set: {len(both)} frames "
           f"(the same {len(kept)} plus {len(rejected)} rejected).", "", "UNKNOWN SHARE"]
    for vid in CFG["dry_run_videos"]:
        cells = [f"{n} {pct((d.place_id == 'unknown').sum(), len(d))} of {len(d)}" for n, s in
                 (("kept", kept), ("rejected", rejected), ("all", both)) for d in [s[s.video_id == vid]]]
        out.append(f"  video {vid}: " + "; ".join(cells))
    out.append("  total: " + "; ".join(f"{n} {pct((d.place_id == 'unknown').sum(), len(d))} of {len(d)}" for n, d in
                                       (("kept", kept), ("rejected", rejected), ("all", both))))

    out += ["", "LABELLED FRAMES BY PLACE", f"  {'place':30}{'kept':>6}{'all':>6}{'signs(kept)':>13}  videos"]
    for place, g in sorted(both[both.place_id != "unknown"].groupby("place_id"), key=lambda x: -len(x[1])):
        k = kept[kept.place_id == place]
        out.append(f"  {place:30}{len(k):>6}{len(g):>6}{(k.quality_tier == 'tier1_signage').sum():>13}  "
                   + ", ".join(sorted(g.video_id.unique())))
    missing = sorted(set(PLACES) - set(both.place_id))
    out.append(f"  no frames yet for {len(missing)} places: {', '.join(missing)}")

    out += ["", "HOW EACH LABEL WAS REACHED (kept / all)"]
    for src in ("sign", "chapter", "narration", "propagated"):
        out.append(f"  {src:12}{(kept.label_source == src).sum():>6}{(both.label_source == src).sum():>6}   "
                   f"confidence {manifest.CONFIDENCE[src]}")

    out += ["", "CHECKS"]
    root_checks = {
        "every kept row has a file and the reverse": checks.files_match_rows(kept, ROOT, PATHS["frames"]),
        "every rejected row has a file and the reverse": checks.files_match_rows(rejected, ROOT, PATHS["rejected"]),
        "every place is in places.yaml": checks.places_exist(both, PLACES),
        f"no place changes and back within {C['jump_window_sec']} s": checks.impossible_jumps(both, C["jump_window_sec"]),
        f"no segment over {C['max_segment_sec_single_anchor']} s on one piece of evidence":
            checks.long_single_anchor(segs, C["max_segment_sec_single_anchor"]),
        f"no place over {C['max_place_share']:.0%} of labelled frames (kept set)":
            checks.dominant_places(kept, C["max_place_share"]),
        f"no place over {C['max_place_share']:.0%} of labelled frames (all set)":
            checks.dominant_places(both, C["max_place_share"]),
        f"unknown share at least {C['unknown_share_min']:.0%} (kept set)":
            checks.share_outside("unknown share", (kept.place_id == "unknown").mean(), C["unknown_share_min"]),
        f"unknown share at least {C['unknown_share_min']:.0%} (all set)":
            checks.share_outside("unknown share", (both.place_id == "unknown").mean(), C["unknown_share_min"]),
        "no video is in both train and test":
            [v for v, g in both.groupby("video_id") if g["split"].nunique() > 1],
    }
    for name, bad in root_checks.items():
        out.append(f"  {'FLAG' if bad else 'ok  '} {name}")
        out += [f"         {b}" for b in bad[:10]]

    out += ["", "UNKNOWN STRETCHES"]
    for s in segs[segs.place_id == "unknown"].itertuples():
        out.append(f"  {s.segment_id} {s.start_sec}-{s.end_sec}s, {s.frames_kept} kept + {s.frames_rejected} rejected: "
                   f"{s.visual_description}" + (f" [suggested: {s.suggested_place_id}]" if s.suggested_place_id else "")
                   + (f" ({s.note})" if s.note else ""))
    out += ["", "LABELLED, BUT WITH A NOTE"]
    for s in segs[(segs.place_id != "unknown") & (segs.note != "")].itertuples():
        out.append(f"  {s.segment_id} {s.start_sec}-{s.end_sec}s {s.place_id}: {s.note}")
    path = ROOT / PATHS["reports"] / "gate2_labelling.txt"
    path.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
