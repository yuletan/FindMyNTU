"""Sample frames from a source video. Source videos are only ever read."""
from pathlib import Path
import shutil
import subprocess

from .common import ROOT, load_config, sample_fps, video_file


def frame_name(video, sec, yaw=None):
    tail = "" if yaw is None else f"_yaw{yaw:03d}"
    return f"{video['upload_date'][:4]}_v{video['video_id']}_{sec:05d}s{tail}.jpg"


def in_ranges(sec, ranges):
    return any(a <= sec < b for a, b, *_ in ranges)


def _filters(video, cfg):
    """One (yaw, filter chain) per output view. Frame n is the first frame at or after n*step seconds."""
    pick = f"select='gte(t,selected_n*{1 / sample_fps(video, cfg):g})'"
    if not video["layout"].startswith("360"):
        return [(None, pick)]
    v = cfg["views_360"]
    crop = "crop=iw:ih/2:0:0," if video["layout"] == "360_top_bottom" else ""
    return [(yaw, f"{pick},{crop}v360=e:flat:yaw={(yaw + 180) % 360 - 180}:pitch=0:h_fov={v['h_fov']}:v_fov={v['v_fov']}"
                  f":w={v['width']}:h={v['height']}") for yaw in v["yaws"]]


def extract(video, out_dir):
    """Write all sampled frames to out_dir once. Finished videos are skipped on a rerun."""
    cfg, out_dir = load_config(), Path(out_dir)
    done = out_dir / ".done"
    if done.exists():
        return
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp = out_dir / "tmp"
    step = 1 / sample_fps(video, cfg)
    for yaw, chain in _filters(video, cfg):
        tmp.mkdir(parents=True)
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(video_file(video["video_id"])),
                        "-an", "-sn", "-vf", chain, "-fps_mode", "vfr", "-q:v", "2",
                        str(tmp / "%06d.jpg")], check=True)
        for p in sorted(tmp.glob("*.jpg")):
            sec = round((int(p.stem) - 1) * step)
            if not in_ranges(sec, video.get("skip", [])):
                p.rename(out_dir / frame_name(video, sec, yaw))
        shutil.rmtree(tmp)
    done.touch()


def sampled_dir(video_id):
    return ROOT / "data" / "sampled" / video_id
