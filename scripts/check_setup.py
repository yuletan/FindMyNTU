"""Check this machine is ready: tools, videos, config, place list. Run before the pipeline."""
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import (ROOT, load_chapters, load_config, load_places, load_videos,  # noqa: E402
                             sample_fps, video_file)

MODELS = {
    "efficientdet_lite0.tflite": "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/latest/efficientdet_lite0.tflite",
    "blaze_face_short_range.tflite": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
}


def main():
    problems = [f"{t} is not on PATH" for t in ("ffmpeg", "ffprobe") if not shutil.which(t)]
    for name in ("cv2", "mediapipe", "rapidocr", "faster_whisper", "imagehash", "rapidfuzz"):
        try:
            __import__(name)
        except Exception as e:
            problems.append(f"cannot import {name}: {e}")
    cfg, places, videos, chapters = load_config(), load_places(), load_videos(), load_chapters()
    for name, url in MODELS.items():
        if not (ROOT / cfg["paths"]["models"] / name).exists():
            problems.append(f"missing model {name}: download {url}")
    total = 0
    for vid, v in videos.items():
        try:
            video_file(vid)
        except FileNotFoundError as e:
            problems.append(str(e))
        skipped = sum(b - a for a, b, _ in v.get("skip", []))
        views = len(cfg["views_360"]["yaws"]) if v["layout"].startswith("360") else 1
        n = round((v["duration_sec"] - skipped) * sample_fps(v, cfg)) * views
        total += n
        flag = "  <- dry run" if vid in cfg["dry_run_videos"] else ""
        print(f"{vid}  {v['layout']:<15}{sample_fps(v, cfg)} fps {n:>6} frames  {len(chapters[vid]):>2} chapters{flag}")
    print(f"\n{len(videos)} videos, about {total} sampled frames, {len(places)} places")
    print("\n".join(f"PROBLEM: {p}" for p in problems) or "Setup OK")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
