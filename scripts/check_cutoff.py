"""Test the three answers of the photo page (confident, not sure, probably not in NTU) on NTU and non-NTU photos.

  python -X utf8 scripts/check_cutoff.py

Run scripts/fetch_non_ntu.py first. Writes outputs/reports/cutoff_check.txt. Thresholds: `matching` in config.yaml.
"""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT, load_config  # noqa: E402
from pipeline.matching import CONFIDENT, NOT_NTU, NOT_SURE, WORK, Matcher, describe, load_model, verdict  # noqa: E402

STORE = WORK / "emb_non_ntu.npz"
TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def non_ntu_vectors():
    files = [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "data/non_ntu").rglob("*")) if p.suffix.lower() in TYPES]
    done = {}
    if STORE.exists():
        z = np.load(STORE)
        done = dict(zip(z["paths"].tolist(), z["vecs"]))
    todo = [f for f in files if f not in done]
    if todo:
        model = load_model()
        for i in range(0, len(todo), 16):
            part = [(f, im) for f in todo[i:i + 16] if (im := cv2.imread(str(ROOT / f))) is not None]
            if part:
                done.update(zip([f for f, _ in part], describe(model, [im for _, im in part])))
        np.savez(STORE, paths=np.array(list(done)), vecs=np.stack(list(done.values())).astype(np.float16))
    return {f: done[f].astype(np.float32) for f in files if f in done}


def main():
    cfg, m = load_config()["matching"], Matcher()
    lines = ["Answer page: test of the three answers", "",
             f"Thresholds: confident at {cfg['confident_min']} or more and {cfg['confident_lead']} ahead of the second place; "
             f"probably not in NTU below {cfg['not_ntu_below']}.",
             f"Reference: {len(m.ref)} labelled NTU images, {m.ref['place_id'].nunique()} places.", "",
             f"{'':42}{'photos':>7}{'confident':>11}{'not sure':>10}{'not NTU':>9}"]

    def row(name, vecs, true=None):
        tops = [m.top(v) for v in vecs]
        got = np.array([verdict([s for _, s, _ in t], cfg) for t in tops])
        lines.append(f"{name:42}{len(got):>7}" + "".join(
            f"{(got == v).mean():>{w}.1%}" for v, w in ((CONFIDENT, 11), (NOT_SURE, 10), (NOT_NTU, 9))))
        return tops, got

    others = non_ntu_vectors()
    wrong = []
    for folder, label in (("choose/lookalike", "Non-NTU, used to choose: look-alikes"), ("choose/other", "Non-NTU, used to choose: other"),
                          ("test/lookalike", "Non-NTU, fresh: look-alikes"), ("test/other", "Non-NTU, fresh: other"),
                          ("own", "Non-NTU, your own")):
        mine = {f: v for f, v in others.items() if f.startswith(f"data/non_ntu/{folder}/")}
        if mine:
            tops, got = row(label, mine.values())
            wrong += [f"  {t[0][1]:.2f} {t[0][0]:22} {f}" for f, t, g in zip(mine, tops, got) if g == CONFIDENT]
    right = []
    for use, label in (("holdout", "NTU, held-back photos"), ("test", "NTU, video 17")):
        d = m.held[m.held["use"] == use]
        tops, got = row(label, m.vectors(d["image_path"]))
        true = d["place_id"].to_numpy()
        first = np.array([t[0][0] for t in tops]) == true
        three = np.array([p in [x[0] for x in t] for p, t in zip(true, tops)])
        for v in (CONFIDENT, NOT_SURE, NOT_NTU):
            k = got == v
            if k.any():
                right.append(f"  {label:24} {v:10} {k.sum():>4} photos: first place right {first[k].mean():.1%}, in the three {three[k].mean():.1%}")
    lines += ["", "How often the place is right, by answer", *right, "", f"Non-NTU photos answered with confidence: {len(wrong)}", *wrong]
    out = ROOT / "outputs/reports/cutoff_check.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
