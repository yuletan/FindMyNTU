"""Automatic sanity checks from section 9 of the spec. Each returns a list of problems."""
from pathlib import Path


def files_match_rows(df, root, frames_dir):
    root = Path(root)
    rows = set(df["frame_path"])
    files = {p.relative_to(root).as_posix() for p in (root / frames_dir).rglob("*.jpg")}
    return ([f"row without file: {p}" for p in sorted(rows - files)]
            + [f"file without row: {p}" for p in sorted(files - rows)])


def places_exist(df, places):
    return [f"place_id not in places.yaml: {p!r}"
            for p in sorted(set(df["place_id"]) - set(places) - {"unknown"})]


def impossible_jumps(df, window_sec):
    """Flag A -> B -> A when both changes happen within the window."""
    out = []
    for vid, g in df[df["place_id"] != "unknown"].groupby("video_id"):
        g = g.assign(t=g["timestamp_sec"].astype(float)).sort_values("t", kind="stable")
        runs = []                                   # [place, first_sec, last_sec]
        for place, t in zip(g["place_id"], g["t"]):
            if runs and runs[-1][0] == place:
                runs[-1][2] = t
            else:
                runs.append([place, t, t])
        for a, b, c in zip(runs, runs[1:], runs[2:]):
            if a[0] == c[0] and c[1] - a[2] <= window_sec:
                out.append(f"video {vid} at {a[2]:.0f}s: {a[0]} -> {b[0]} -> {c[0]}")
    return out


def long_single_anchor(segments, max_sec):
    """Segments need columns: segment_id, start_sec, end_sec, place_id, anchor_count."""
    s = segments[segments["place_id"] != "unknown"]
    length = s["end_sec"].astype(float) - s["start_sec"].astype(float)
    return [f"segment over {max_sec}s on one anchor: {i}"
            for i in s.loc[(length > max_sec) & (s["anchor_count"].astype(int) <= 1), "segment_id"]]


def dominant_places(df, max_share):
    share = df.loc[df["place_id"] != "unknown", "place_id"].value_counts(normalize=True)
    return [f"{p} holds {v:.0%} of labelled frames" for p, v in share.items() if v > max_share]


def share_outside(name, value, low=0.0, high=1.0):
    return [] if low <= value <= high else [f"{name} is {value:.0%}, expected {low:.0%} to {high:.0%}"]
