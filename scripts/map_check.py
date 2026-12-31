"""Double-check the labels against the campus map: can a person get from one proven point to the next in the time shown?

python -X utf8 scripts/map_check.py      Map data (c) OpenStreetMap contributors, ODbL.

Distances are straight lines between outlines, so they are the least a person must cover. The map only raises questions;
it never changes a label. Pictures go to data/map/ (local).
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from shapely.geometry import Point, Polygon  # noqa: E402
from shapely.ops import nearest_points, unary_union  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT, load_config  # noqa: E402
from pipeline.labelling import load_timeline  # noqa: E402

LAT0, LON0 = 1.3445, 103.682
WALK, FAST = 1.8, 3.5        # m/s: above WALK is hurried, above FAST needs a cut or sped-up footage


def xy(lat, lon):
    return (lon - LON0) * 111_290, (lat - LAT0) * 110_575


def judge(speed, cuts):
    if speed <= WALK:
        return "ok"
    return ("hurried" if speed <= FAST else "too fast to walk") + (
        ": there is a cut" if cuts else ": footage is sped up, or a point is wrong")


def main():
    osm = json.loads((ROOT / "maps" / "ntu_osm.json").read_text(encoding="utf-8"))
    shapes = {}
    for b in osm["areas"]:
        shapes.setdefault(b["name"], []).append(Polygon([xy(*p) for p in b["outline"]]).buffer(0))
    shapes = {k: unary_union(v) for k, v in shapes.items()}
    notes = yaml.safe_load((ROOT / "labels" / "route_points.yaml").read_text(encoding="utf-8"))
    out = ["MAP CHECK", "Map data (c) OpenStreetMap contributors, ODbL.",
           "Speed is the slowest possible: straight-line distance / time between two proven points.",
           "0 m means the same or touching buildings, so the map cannot test that step.",
           "Videos 09 (fixed 360 viewpoints) and 11 (all inside Gaia) have no route to test.", ""]
    for vid, points in notes["routes"].items():
        cuts = load_timeline(vid)["cuts"]
        geo = [(t, shapes[w] if isinstance(w, str) else Point(xy(*w)), what) for t, w, what in points]
        out.append(f"VIDEO {vid}")
        for (t1, g1, a), (t2, g2, b) in zip(geo, geo[1:]):
            d, dt = g1.distance(g2), t2 - t1
            cut = sum(t1 < c <= t2 for c in cuts)
            v = d / dt
            verdict = judge(v, cut)
            out.append(f"  {t1:>4}-{t2:<4}s {d:4.0f} m in {dt:3} s = {v:3.1f} m/s, {cut} cuts  {verdict:12} | {a} -> {b}")
        out.append("")
        draw(vid, osm, shapes, geo)
    out.append("FINDINGS (label before -> label after, approved by the user)")
    for f in notes["findings"]:
        out.append(f"  {f['video']} at {f['t'][0]}-{f['t'][1]} s: {f['now']} -> {f['proposed']}. {f['why']}")
    (ROOT / load_config()["paths"]["reports"] / "map_check.txt").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


def draw(vid, osm, shapes, geo):
    fig, ax = plt.subplots(figsize=(13, 15))
    for line in osm["paths"]:
        ax.plot(*zip(*(xy(*p) for p in line)), color="#cfcfcf", lw=.8, zorder=1)
    route, last = [], None
    for _, g, _ in geo:                      # stand at the edge of the building nearest to the previous point
        p = g if g.geom_type == "Point" else (nearest_points(g, last)[0] if last and not g.contains(last)
                                              else (last or g.representative_point()))
        route.append((p.x, p.y))
        last = p
    for name, s in shapes.items():
        for q in getattr(s, "geoms", [s]):
            used = any(g is s or (g.geom_type == "Point" and q.contains(g)) for _, g, _ in geo)
            ax.fill(*q.exterior.xy, color="#ffd27f" if used else "#e9edf2", ec="#8a94a3", lw=.6, zorder=2)
        if not name.startswith("unnamed") and s.area > 1500 or name in ("LT19A", "Tan Chin Tuan Lecture Theatre"):
            c = s.representative_point()
            ax.text(c.x, c.y, name.split("(")[0][:32], fontsize=6.5, ha="center", color="#444", zorder=3, clip_on=True)
    ax.plot(*zip(*route), color="#1766c2", lw=2, zorder=4)
    dots = []                                # points closer than 12 m share one dot, e.g. "9,10"
    for i, p in enumerate(route):
        near = next((d for d in dots if Point(d[0]).distance(Point(p)) < 12), None)
        near[1].append(str(i + 1)) if near else dots.append((p, [str(i + 1)]))
    for (x, y), nums in dots:
        ax.text(x, y, ",".join(nums), color="w", ha="center", va="center", fontsize=8, zorder=6,
                bbox={"boxstyle": "round,pad=0.35", "fc": "#c0392b", "ec": "w"})
    ax.legend([plt.Line2D([], [], marker="o", ls="", color="#c0392b")] * len(geo),
              [f"{i + 1}. {t // 60}:{t % 60:02} {what}" for i, (t, _, what) in enumerate(geo)], loc="upper right", fontsize=9)
    xs, ys = zip(*route)
    ax.set(xlim=(min(xs) - 130, max(xs) + 230), ylim=(min(ys) - 80, max(ys) + 130), xticks=[], yticks=[], aspect="equal",
           title=f"Video {vid}: route between proven points (lines are not the exact path)  (c) OpenStreetMap contributors")
    path = ROOT / "data" / "map" / f"video_{vid}_route.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
