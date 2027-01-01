"""Compare the classifier trained on Kaggle with the photo page as it is now (v2), on the benchmark photos.

  python -X utf8 scripts/compare_trained.py NAME [path of findmyntu_classifier.zip]

NAME, e.g. trained1, names the result files outputs/benchmarks/NAME.json and NAME.csv. The zip is looked for in
data/kaggle/. Changes nothing on the page. How to train and how to read the result: docs/training.md
"""
from pathlib import Path
import datetime
import json
import sys
import zipfile

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT, load_config, load_shops  # noqa: E402
from pipeline.matching import CONFIDENT, NOT_NTU, NOT_SURE, WORK, Matcher, describe, load_model, verdict  # noqa: E402
from pipeline.text_evidence import Reader, combine  # noqa: E402

OUT = ROOT / "outputs" / "benchmarks"
ZIP = ROOT / "data" / "kaggle" / "findmyntu_classifier.zip"
NOW, METHODS = "now", ("classifier", "trained match")
RETUNED = "now, new cutoffs"       # new cutoffs alone change how many answers are confident; training gets no credit for that


def load_trained(path):
    """(network, one unit vector per place, settings, cross-validation scores)"""
    import io
    from safetensors.torch import load
    with zipfile.ZipFile(path) as z:
        state, info = load(z.read("classifier.safetensors")), json.loads(z.read("classifier.json"))
        with np.load(io.BytesIO(z.read("cv_scores.npz"))) as f:
            cv = {k: f[k] for k in f.files if k != "use"}
    head, model = state.pop("head").numpy(), load_model()
    if model.load_state_dict(state, strict=False).unexpected_keys:
        raise SystemExit("The zip does not fit the MegaLoc network.")
    return model, head, info, cv


def embed(model, paths, what):
    out = []
    for i in range(0, len(paths), 16):
        out.append(describe(model, [cv2.imread(str(ROOT / p)) for p in paths[i:i + 16]]))
        if i % 800 == 0:
            print(f"{what}: {i}/{len(paths)}", flush=True)
    return np.concatenate(out)


def best_per_place(sim, place, places):
    return np.stack([sim[:, place == p].max(1) for p in places], 1)


def top_two(scores):
    s = np.sort(scores, 1)
    return s[:, -1], s[:, -1] - s[:, -2]


def choose_cutoffs(scores, right, other, now, now_right, now_other, cfg):
    """Cutoffs for scores on another scale, matched to the present page on the cross-validation photos.

    Turn away at least as many non-NTU photos as now. Then let as many answers as possible be confident, with no
    larger share of them wrong and no more non-NTU photos confident than now.
    """
    def confident(s, low, lead):
        a, b = top_two(s)
        return (a >= low) & (b >= lead)

    away = (now_other.max(1) < cfg["not_ntu_below"]).mean()
    best_other = np.sort(other.max(1))
    k = int(np.ceil(away * len(best_other)))
    below = float(np.nextafter(best_other[k - 1], 2, dtype=np.float32)) if k else -1.0
    c = confident(now, cfg["confident_min"], cfg["confident_lead"])
    allowed = (~now_right[c]).mean() if c.any() else 0.0
    allowed_other = confident(now_other, cfg["confident_min"], cfg["confident_lead"]).sum()
    a, b = top_two(scores)
    found = (0, float(a.max()) + 1, 0.0)           # if nothing is good enough, never confident
    for low in np.unique(np.quantile(a, np.linspace(0, 1, 101))):
        for lead in np.unique(np.quantile(b, np.linspace(0, .9, 91))):
            c = (a >= low) & (b >= lead)
            if low >= below and c.sum() > found[0] and (~right[c]).mean() <= allowed and confident(other, low, lead).sum() <= allowed_other:
                found = (int(c.sum()), float(low), float(lead))
    # Text adds a fixed amount to a score, so it has to grow or shrink with the spread of the scores
    spread = float(np.subtract(*np.quantile(a, [.75, .25])) / np.subtract(*np.quantile(now.max(1), [.75, .25])))
    return cfg | dict(not_ntu_below=below, confident_min=found[1], confident_lead=found[2],
                      text_strong=cfg["text_strong"] * spread, text_weak=cfg["text_weak"] * spread)


def places_in_text(texts, places, cfg):
    """{path: (strong place ids, weak place ids)}, read again with the page's own rules where v2 found any place."""
    reader, out = Reader(places, load_shops()), {}
    for p, text in texts.items():
        found = any(x["places"] for x in json.loads(text))
        out[p] = reader.rules.read(reader.start(cv2.imread(str(ROOT / p))).result(), cfg["text_min_score"])[1:] if found else (set(), set())
    return out


def judge(scores, order, strong, weak, places, cfg):
    """One photo -> (verdict and top 3 from the photo alone, the same with text)."""
    s = dict(zip(order, map(float, scores)))
    top = sorted(s, key=lambda p: -s[p])
    return (verdict([s[p] for p in top], cfg), top[:3]), (lambda v, o: (v, o[:3]))(*combine(s, strong, weak, places, cfg))


def difference(old, new, group, n=10000):
    """Mean of new minus old with a 95% range. Draws whole scenes, because photos of one scene are right or wrong together."""
    d = pd.DataFrame(dict(d=new.astype(float) - old.astype(float), g=group)).groupby("g")["d"].agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(0).integers(0, len(d), (n, len(d)))
    draws = d[pick, 0].sum(1) / d[pick, 1].sum(1)
    return [round(float(x), 4) for x in (d[:, 0].sum() / d[:, 1].sum(), *np.quantile(draws, [.025, .975]))]


def main():
    name, path = sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else ZIP
    if (OUT / f"{name}.json").exists():
        raise SystemExit(f"outputs/benchmarks/{name}.json exists. Choose another name.")
    m, cfg = Matcher(), load_config()["matching"]
    model, head, info, cv = load_trained(path)
    order = info["places"]
    if set(order) != set(m.place):
        raise SystemExit("The classifier was trained on other places than the reference images have now.")

    v2 = pd.read_csv(WORK / "benchmark" / "v2.csv", keep_default_na=False)
    texts = v2[v2["mode"] == "photo_and_text"].set_index("image_path")
    paths, true = list(texts.index), texts["true"].to_numpy()
    text = places_in_text(texts["text"], m.places, cfg)
    group = m.held.drop_duplicates("image_path").set_index("image_path")["group"]
    manifest = pd.read_csv(WORK / "training_manifest.csv", dtype=str, keep_default_na=False)
    by_path = manifest.drop_duplicates("image_path").set_index("image_path")["group"]
    group = group.reindex(group.index.union(by_path.index)).fillna(by_path)

    ref = embed(model, list(m.ref["image_path"]), "reference images")
    mine = embed(model, paths, "benchmark photos")
    scores = dict(zip(METHODS, (mine @ head.T, best_per_place(mine @ ref.T, m.place, order))))
    z = np.load(WORK / "emb_non_ntu.npz")
    old = {**{str(p): v for p, v in zip(z["paths"], z["vecs"])}, **{p: m.vecs[i] for p, i in m.at.items()}}
    scores[RETUNED] = best_per_place(np.stack([old[p] for p in paths]).astype(np.float32) @ m.R.T, m.place, order)

    use = cv["known"] & cv["photo"]
    y, s = cv["y"][use], dict(zip(info["methods"], cv["scores"][:, use]))
    other = dict(zip(info["methods"], cv["other"]))
    s[RETUNED], other[RETUNED] = s[NOW], other[NOW]
    settings = {k: choose_cutoffs(s[k], s[k].argmax(1) == y, other[k], s[NOW], s[NOW].argmax(1) == y, other[NOW], cfg) for k in scores}

    rows = [dict(set=r["set"], method=NOW, mode=r["mode"], image_path=r["image_path"], true=r["true"], verdict=r["verdict"], top3=r["top3"])
            for r in v2.to_dict("records")]
    for method in scores:
        for i, p in enumerate(paths):
            both = judge(scores[method][i], order, *text[p], m.places, settings[method])
            rows += [dict(set=texts["set"][p], method=method, mode=mode, image_path=p, true=true[i], verdict=v, top3=" ".join(top))
                     for mode, (v, top) in zip(("photo_only", "photo_and_text"), both)]
    rows = pd.DataFrame(rows)
    rows["right"] = [t.split()[0] == x for t, x in zip(rows["top3"], rows["true"])]
    rows["in_top3"] = [x in t.split() for t, x in zip(rows["top3"], rows["true"])]

    table, versus = [], {}
    for (g, mode, method), r in rows.groupby(["set", "mode", "method"], sort=False):
        line = dict(set=g, mode=mode, method=method, photos=len(r), **{v: round((r["verdict"] == v).mean(), 4) for v in (CONFIDENT, NOT_SURE, NOT_NTU)})
        if g.startswith("ntu"):
            sure = r["verdict"] == CONFIDENT
            line |= dict(first_right=round(r["right"].mean(), 4), top3_right=round(r["in_top3"].mean(), 4),
                         confident_right=round(r["right"][sure].mean(), 4) if sure.any() else None, confident_wrong_photos=int((sure & ~r["right"]).sum()))
            if method != NOW:
                old = rows[(rows["set"] == g) & (rows["mode"] == mode) & (rows["method"] == NOW)].set_index("image_path")["right"]
                new = r.set_index("image_path")["right"]
                d, low, high = difference(old, new[old.index], group[old.index].to_numpy())
                versus[f"{g}, {mode}, {method}"] = dict(first_right_change=d, low=low, high=high, wrong_to_right=int((~old & new).sum()),
                                                        right_to_wrong=int((old & ~new).sum()))
        table.append(line)
    doc = dict(name=name, date=datetime.date.today().isoformat(), baseline="v2", training={k: v for k, v in info.items() if k != "places"},
               settings=settings, results=table, against_now=versus)
    (WORK / "benchmark").mkdir(exist_ok=True)
    rows.to_csv(WORK / "benchmark" / f"{name}.csv", index=False, encoding="utf-8", lineterminator="\n")
    pd.DataFrame(table).to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
    (OUT / f"{name}.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(pd.DataFrame(table).to_string(index=False))
    print("\nFirst place right, compared with now (change, 95% range):")
    print(pd.DataFrame(versus).T.to_string())


if __name__ == "__main__":
    main()
