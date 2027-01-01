"""Turn the reviewed timelines in labels/NN.yaml into one label per frame.

The rules are enforced here, not trusted: evidence reaches at most `propagate_max_sec`, and it never crosses a cut,
except a chapter title (it covers every shot of its chapter) or a video whose title names one building (`whole_video`).
"""
from pathlib import Path

import yaml

from .common import ROOT
from .manifest import CONFIDENCE

KINDS = {"sign", "chapter", "narration", "landmark", "match", "human"}   # human: the user confirmed the place for this stretch
KEYS = {"t", "place", "zone", "level", "level_at", "level_why", "why", "see", "suggest", "note"}


def load_timeline(video_id, path=None):
    return yaml.safe_load(Path(path or ROOT / "labels" / f"{video_id}.yaml").read_text(encoding="utf-8"))


def _span(t):
    return (t, t) if isinstance(t, (int, float)) else tuple(t)


def _gap(sec, span):
    return max(span[0] - sec, sec - span[1], 0)


def _cut_between(sec, span, cuts):
    """Frame n is taken at n seconds, so a cut at 8.48 separates frames 8 and 9."""
    a, b = (sec, span[0]) if sec < span[0] else (span[1], sec)
    return any(a < c <= b for c in cuts)


def label_source(sec, segment, timeline, cfg):
    """Strongest evidence that reaches this second, or None."""
    whole, cuts, found = bool(timeline.get("whole_video")), timeline["cuts"], set()
    for when, kind, _ in segment["why"]:
        span = _span(when)
        gap = _gap(sec, span)
        free = whole or kind == "chapter" or not _cut_between(sec, span, cuts)
        if kind == "human":                       # holds for exactly the stretch the user confirmed, cuts included
            if gap == 0:
                found.add("human")
            continue
        if gap > cfg["propagate_max_sec"] or not free:
            continue
        if kind == "chapter" and sec >= span[0]:
            found.add("chapter")
        elif kind == "sign" and gap == 0:
            found.add("sign")
        elif kind == "narration" and gap <= cfg["speech_window_sec"]:
            found.add("narration")
        elif kind != "chapter":
            found.add("propagated")
    return next((s for s in ("human", "sign", "chapter", "narration", "propagated") if s in found), None)


def sign_at(sec, timeline):
    """Return (`here` | `direction` | '', text). A `here` sign wins. '' with text: the sign names something else."""
    hits = [(kind, text) for a, b, kind, text in timeline["signs"] if a <= sec <= b]
    for seg in timeline["segments"]:
        hits += [("here", text) for when, kind, text in seg["why"]
                 if kind == "sign" and _gap(sec, _span(when)) == 0]
    hits += [("", text) for seg in timeline["segments"] for when, kind, text in seg["why"]
             if kind == "landmark" and _gap(sec, _span(when)) == 0]
    texts = {k: " | ".join(dict.fromkeys(t for kind, t in hits if kind == k)) for k in ("here", "direction", "other", "")}
    return next((("" if k == "other" else k, t) for k, t in texts.items() if t), ("", ""))


def problems(video_id, timeline, places, cfg, last_sec):
    """Everything that breaks a labelling rule. Must be empty before anything is written."""
    out, expected = [], 0
    for s in timeline["segments"]:
        a, b = s["t"]
        where = f"video {video_id} {a}-{b}s"
        if a != expected or b < a:
            out.append(f"{where}: expected to start at {expected}")
        expected = b + 1
        if bad := set(s) - KEYS:
            out.append(f"{where}: unexpected keys {bad}")
        if bad := {w[1] for w in s["why"]} - KINDS:
            out.append(f"{where}: unknown evidence kind {bad}")
        if s.get("suggest") and s["suggest"] not in places:
            out.append(f"{where}: suggested place {s['suggest']} is not in places.yaml")
        if s["place"] == "unknown":
            continue
        if s["place"] not in places:
            out.append(f"{where}: {s['place']} is not in places.yaml")
        elif s.get("zone") and s["zone"] not in places[s["place"]].get("zones", []):
            out.append(f"{where}: zone {s['zone']} is not listed for {s['place']}")
        if s.get("level") and not all(any(abs(t - x) <= cfg["propagate_max_sec"] for x in s.get("level_at", []))
                                      for t in (a, b)):
            out.append(f"{where}: level without evidence close enough")
        bare = [t for t in range(a, b + 1) if label_source(t, s, timeline, cfg) is None]
        if bare:
            out.append(f"{where}: no evidence reaches {bare[0]}-{bare[-1]}s ({len(bare)} frames)")
    for c in timeline.get("confirmed", []):
        if c["place"] not in places or (c.get("zone") and c["zone"] not in places[c["place"]].get("zones", [])):
            out.append(f"video {video_id} {c['t']}: confirmed place {c['place']} is not in places.yaml")
    if expected != last_sec + 1:
        out.append(f"video {video_id}: timeline ends at {expected - 1}, frames end at {last_sec}")
    return out


def confirmed(sec, yaw, timeline):
    """The place a person confirmed for this second, and for this view of a 360 video, or None."""
    return next((c for c in timeline.get("confirmed", []) if _gap(sec, c["t"]) == 0 and c.get("yaw", yaw) == yaw), None)


def label_frame(sec, reason, segment, segment_id, timeline, cfg, yaw=""):
    """Manifest label columns for one frame. A blank frame shows nothing, so it is always unknown."""
    if fixed := confirmed(sec, yaw, timeline):
        segment = {**fixed, "why": [[fixed["t"], "human", "user"]]}
    known = segment["place"] != "unknown" and reason != "blank"
    source = label_source(sec, segment, timeline, cfg) if known else ""
    kind, text = sign_at(sec, timeline)
    return dict(segment_id=segment_id, place_id=segment["place"] if known else "unknown",
                zone=segment.get("zone", "") if known else "", level=segment.get("level", "") if known else "",
                quality_tier=("tier1_signage" if kind == "here" else "tier2_background") if known else "",
                sign_type=kind, ocr_text=text, label_source=source, label_confidence=CONFIDENCE.get(source, ""),
                visual_description=segment["see"])
