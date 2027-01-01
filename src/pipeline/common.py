"""Config, place list, video registry and chapters."""
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _yaml(name):
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


def load_config():
    return _yaml("config.yaml")


def load_places():
    """Return {place_id: entry}. Raises on duplicate ids, clashing aliases or bad parents."""
    entries = _yaml("places.yaml")["places"]
    places, names = {}, {}
    for p in entries:
        pid = p["place_id"]
        if pid == "unknown" or not re.fullmatch(r"[a-z0-9_]+", pid):
            raise ValueError(f"bad place_id: {pid}")
        if pid in places:
            raise ValueError(f"duplicate place_id: {pid}")
        places[pid] = p
        for n in {p["name"].casefold(), *(a.casefold() for a in p["aliases"])}:
            if n in names:
                raise ValueError(f"alias {n!r} is used by both {names[n]} and {pid}")
            names[n] = pid
    for pid, p in places.items():
        if p["parent"] is not None and p["parent"] not in places:
            raise ValueError(f"{pid}: unknown parent {p['parent']}")
    return places


def load_shops():
    """Return {zone: [shop names as written on signs]}."""
    return _yaml("places.yaml")["shops"]


def load_videos():
    return {v["video_id"]: v for v in _yaml("videos.yaml")}


def video_file(video_id):
    """Find a source video by number, so the non-ASCII title is never typed anywhere."""
    hits = list((ROOT / load_config()["paths"]["raw_videos"]).glob(f"{video_id} - *"))
    if len(hits) != 1:
        raise FileNotFoundError(f"video {video_id}: expected 1 file, found {len(hits)}")
    return hits[0]


def sample_fps(video, cfg):
    s = cfg["sampling"]
    return s["fps_long"] if video["duration_sec"] > s["long_video_minutes"] * 60 else s["fps"]


def load_chapters():
    """Parse ntu_video_chapters.md into {video_id: [(start_sec, title), ...]}."""
    chapters, current = {}, None
    for line in (ROOT / "ntu_video_chapters.md").read_text(encoding="utf-8").splitlines():
        if m := re.match(r"## (\d\d) \(", line):
            current = chapters.setdefault(m[1], [])
        elif current is not None and (m := re.match(r"\s+- (\d+):(\d\d) (.+)", line)):
            current.append((int(m[1]) * 60 + int(m[2]), m[3].strip()))
    return chapters
