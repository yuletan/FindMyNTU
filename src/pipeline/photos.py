"""Labels for the private photos: the folder names the place, exceptions override it."""
import hashlib

import numpy as np
import pandas as pd

UNKNOWN = "unknown"


def split_label(label, places):
    """'place/zone' -> (place, zone). Raises if either is missing from places.yaml."""
    place, _, zone = label.partition("/")
    if place != UNKNOWN and place not in places:
        raise ValueError(f"unknown place: {label}")
    if zone and zone not in places[place]["zones"]:
        raise ValueError(f"unknown zone: {label}")
    return place, zone


def exceptions(doc):
    """{'rank.photo_index': (label, reason)}. Raises if a photo is listed twice."""
    out = {}
    for e in doc["exceptions"]:
        for ref in e["photos"]:
            if ref in out:
                raise ValueError(f"photo {ref} is listed twice")
            out[ref] = (e["label"], e["reason"])
    return out


def confirmed(doc):
    """Exceptions the user confirmed: no second opinion needed."""
    return {ref for e in doc["exceptions"] if e.get("confirmed") for ref in e["photos"]}


def reject_reason(row, exception, cfg):
    """Why a photo cannot be used, or ''. `keep` overrides the photo-type model only, never people or blur."""
    f = cfg["filter"]
    if exception == "skip":
        return "no_spot"
    if exception != "keep" and row["p_place"] <= cfg["photos"]["min_place_score"]:
        return "not_a_place"
    if row["face_on_person_pct"] > f["max_face_pct"]:
        return "face"
    if row["person_pct"] > f["max_person_pct"]:
        return "people"
    if row["close_up_pct"] > f["max_close_up_pct"]:
        return "close_up"
    if row["blur_effect"] > f["blur_effect_max"]:
        return "blur"
    return ""


def groups(vecs, keys, threshold):
    """Group ids: photos join if they look like the same scene, or share a key (same folder and posting date)."""
    parent = list(range(len(vecs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, key in enumerate(keys):
        if key is not None:
            parent[find(i)] = find(first.setdefault(key, i))
    for i in range(len(vecs)):
        for j in np.flatnonzero(vecs[i + 1:] @ vecs[i] >= threshold) + i + 1:
            parent[find(int(j))] = find(i)
    return [find(i) for i in range(len(vecs))]


def holdout(df, share, min_groups):
    """Boolean Series: whole groups held back per place, chosen by hash so that reruns agree.
    A group that spans two places stays in training, or it would sit on both sides of the split."""
    out = pd.Series(False, index=df.index)
    single = df.groupby("group")["place_id"].transform("nunique") == 1
    for _, rows in df[single].groupby("place_id"):
        sizes = rows.groupby("group").size()
        if len(sizes) < min_groups:
            continue
        order = sorted(sizes.index, key=lambda g: hashlib.sha1(str(g).encode()).hexdigest())
        taken, target = 0, share * len(rows)
        for g in order:
            if taken + sizes[g] <= target * 1.25:
                out[rows.index[rows["group"] == g]] = True
                taken += sizes[g]
    return out
