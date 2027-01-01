"""Benchmark the photo page: how often it is right, and how long one photo takes. What it measures: docs/benchmark.md

  python -X utf8 scripts/benchmark.py NAME [v2]    e.g. v2.1. Writes outputs/benchmarks/NAME.json and NAME.csv

Calls the page's own answer function, one photo at a time, from the bytes of the file to the finished answer,
with and without reading the text (OCR). v1 was made before the page could read text.
Runs the version set under matching in config.yaml, or the one given as second word.
If it is stopped, run the same command again: it goes on after the last finished photo.
"""
from pathlib import Path
import datetime
import json
import platform
import sys
import threading
import time

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve import answer  # noqa: E402  (also puts src/ on the path)
from pipeline.common import ROOT, load_config, load_shops  # noqa: E402
from pipeline.details import Details  # noqa: E402
from pipeline.matching import CONFIDENT, NOT_NTU, NOT_SURE, WORK, Matcher, load_model  # noqa: E402
from pipeline.text_evidence import Reader  # noqa: E402

OUT = ROOT / "outputs" / "benchmarks"
ROWS = WORK / "benchmark"      # names private photos and holds their text, so it stays local
MODES = ("photo_only", "photo_and_text")


def questions(matcher):
    """(set name, path, true place or '') for every benchmark photo."""
    for use, name in (("holdout", "ntu_held_back"), ("test", "ntu_video_17")):
        d = matcher.held[matcher.held["use"] == use]
        yield from ((name, p, true) for p, true in zip(d["image_path"], d["place_id"]))
    for kind in ("lookalike", "other"):
        for p in sorted((ROOT / "data/non_ntu/test" / kind).glob("*.jpg")):
            yield f"non_ntu_{kind}", p.relative_to(ROOT).as_posix(), ""


def summary(rows):
    out = {"photos": len(rows), "seconds_median": round(rows["seconds"].median(), 3),
           "seconds_p95": round(rows["seconds"].quantile(.95), 3)}
    for v in (CONFIDENT, NOT_SURE, NOT_NTU):
        out[v] = round((rows["verdict"] == v).mean(), 4)
    if (rows["true"] != "").all():
        sure = rows["verdict"] == CONFIDENT
        out |= {"first_right": round(rows["right"].mean(), 4), "top3_right": round(rows["in_top3"].mean(), 4),
                "confident_right": round(rows["right"][sure].mean(), 4),
                "confident_wrong_photos": int((sure & ~rows["right"]).sum())}
    return out


def changes(rows):
    """Photos where reading the text changed the first place, on the same photos."""
    a, b = (rows[rows["mode"] == m].set_index("image_path") for m in MODES)
    out = {"verdict_changed": int((a["verdict"] != b["verdict"]).sum()),
           "photos_with_strong_text": int(b["text"].str.contains('"kind": "strong"').sum()),
           "photos_with_weak_text": int(b["text"].str.contains('"kind": "weak"').sum())}
    if (a["true"] != "").all():
        out |= {"wrong_to_right": int((~a["right"] & b["right"]).sum()), "right_to_wrong": int((a["right"] & ~b["right"]).sum())}
    return out


def main():
    name = sys.argv[1]
    t = time.perf_counter()
    matcher, model, cfg, lock = Matcher(), load_model(), load_config()["matching"], threading.Lock()
    cfg["version"] = sys.argv[2] if len(sys.argv) > 2 else cfg["version"]
    if (OUT / f"{name}.json").exists():
        raise SystemExit(f"outputs/benchmarks/{name}.json exists. Choose another name.")
    details = Details(matcher.ref["image_path"]) if cfg["version"] == "v2.1" else None
    load = time.perf_counter() - t
    t = time.perf_counter()
    reader = Reader(matcher.places, load_shops())
    todo = list(questions(matcher))
    reader.start(cv2.imread(str(ROOT / todo[0][1]))).result()
    load_reader = time.perf_counter() - t
    ids = {p["name"]: pid for pid, p in matcher.places.items()}
    for _, p, _ in todo[:3]:                                   # warm up, not counted
        for r in (None, reader):
            answer(matcher, model, lock, cfg, (ROOT / p).read_bytes(), reader=r, details=details)
    ROWS.mkdir(exist_ok=True)
    part = ROWS / f"{name}.part.jsonl"                         # first line: what is being tested; then one line per photo
    head = json.dumps([cfg, len(matcher.ref), [list(x) for x in todo]])
    lines = part.read_text(encoding="utf-8").split("\n")[:-1] if part.exists() else []     # drops a half-written last line
    if lines and lines[0] != head:
        raise SystemExit(f"{part} was made with other settings or photos. Delete it or choose another name.")
    part.write_text("".join(x + "\n" for x in lines or [head]), encoding="utf-8", newline="\n")
    rows = [row for x in lines[1:] for row in json.loads(x)]
    print(f"{len(rows) // 2} of {len(todo)} photos were done before", flush=True)
    for i, (group, p, true) in list(enumerate(todo))[len(rows) // 2:]:
        data = (ROOT / p).read_bytes()
        # Both ways on the same photo, taking turns to go first, so a slow moment of the computer hits both alike
        for mode, r in list(zip(MODES, (None, reader)))[::1 if i % 2 else -1]:
            t = time.perf_counter()
            a = answer(matcher, model, lock, cfg, data, reader=r, details=details)
            seconds = time.perf_counter() - t
            top = [ids[x["name"]] for x in a["places"]]
            rows.append(dict(set=group, mode=mode, image_path=p, true=true, seconds=round(seconds, 4), verdict=a["verdict"],
                             first=top[0], top3=" ".join(top), score=a["places"][0]["score"], second_look=a["second_look"], collage=a["collage"] is not None, right=top[0] == true,
                             in_top3=true in top, text=json.dumps(a["text"], ensure_ascii=False)))
        with part.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rows[-2:], ensure_ascii=False) + "\n")
        if i % 200 == 199:
            print(f"{i + 1}/{len(todo)}", flush=True)
    rows = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    rows.to_csv(ROWS / f"{name}.csv", index=False, encoding="utf-8", lineterminator="\n")
    table = [dict(set=g, mode=m, **summary(rows[(rows["set"] == g) & (rows["mode"] == m)])) for g in rows["set"].unique() for m in MODES]
    pd.DataFrame(table).to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
    doc = {"name": name, "date": datetime.date.today().isoformat(), "computer": f"{platform.processor()}, no GPU",
           "reference_images": len(matcher.ref), "reference_places": int(matcher.ref["place_id"].nunique()), "settings": cfg,
           "load_seconds": round(load, 1), "load_reader_seconds": round(load_reader, 1), "results": table,
           "changes": {g: changes(r) for g, r in rows.groupby("set", sort=False)}}
    (OUT / f"{name}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    part.unlink()
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
