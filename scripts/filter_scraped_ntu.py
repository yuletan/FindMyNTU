"""Score scraped NTU candidates: basic photo quality, duplicate check, MegaLoc place match, SigLIP kind.

  python -X utf8 scripts/filter_scraped_ntu.py
  python -X utf8 scripts/filter_scraped_ntu.py --places hall_8,canteen_16

Reads data/scraped_ntu/candidates.csv (from scripts/scrape_ntu_images.py), reuses the local models and
pipeline rules, and writes data/scraped_ntu/candidates_filtered.csv plus contact sheets in
data/scraped_ntu/sheets/. Everything stays local.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from pipeline.common import load_config  # noqa: E402
from pipeline.filtering import measure  # noqa: E402
from pipeline.matching import Matcher, load_model, pixels  # noqa: E402
from pipeline.sheets import contact_sheet  # noqa: E402
from measure_photos import KINDS  # noqa: E402

OUT = ROOT / "data" / "scraped_ntu"
SIGLIP = ("ViT-B-16-SigLIP", "webli")
BATCH = 16
SAME_PHOTO_MAX = 10   # conservative near-duplicate threshold, separate from the frame-sequence rule


def embed(paths, kind: str):
    cache = OUT / f"emb_{kind}.npz"
    done = dict(zip(*((lambda z: (z["paths"], z["vecs"]))(np.load(cache)) if cache.exists()
                     else (np.array([], dtype=str), np.empty((0, 1), dtype=np.float16)))))
    todo = [p for p in paths if p not in done]
    if not todo:
        return done
    if kind == "megaloc":
        model, size, mean, std = load_model(), 322, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    else:
        import open_clip
        model, _, _ = open_clip.create_model_and_transforms(*SIGLIP)
        model = model.eval().encode_image
        size, mean, std = 224, [0.5] * 3, [0.5] * 3
    t0 = time.time()
    for i in range(0, len(todo), BATCH):
        part = todo[i:i + BATCH]
        with torch.inference_mode():
            v = model(torch.stack([torch.from_numpy(pixels(cv2.imread(str(ROOT / p)), size, mean, std)) for p in part]))
        v = torch.nn.functional.normalize(v, dim=1).numpy().astype(np.float16)
        done.update(zip(part, v))
        if i % (BATCH * 10) == 0:
            np.savez(cache, paths=np.array(list(done)), vecs=np.stack(list(done.values())))
            print(f"  {kind} {min(i + BATCH, len(todo))}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    np.savez(cache, paths=np.array(list(done)), vecs=np.stack(list(done.values())))
    print(f"  {kind}: {len(done)} embedded ({len(todo)} new, {time.time() - t0:.0f}s)", flush=True)
    return done


def p_place(vecs):
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(*SIGLIP)
    tok = open_clip.get_tokenizer(SIGLIP[0])
    texts = [t for k, v in KINDS.items() if k == "place" for t in v]
    others = [t for k, v in KINDS.items() if k != "place" for t in v]
    with torch.inference_mode():
        t = torch.nn.functional.normalize(model.eval().encode_text(tok(texts + others)), dim=1).numpy()
        scale = float(model.logit_scale.exp())
    s = vecs.astype(np.float32) @ t.T * scale
    p = np.exp(s - s.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p[:, :len(texts)].sum(1).round(4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--places", help="comma separated place_ids")
    args = ap.parse_args()

    cfg = load_config()
    f = cfg["filter"]
    cand = pd.read_csv(OUT / "candidates.csv", dtype=str, keep_default_na=False)
    cand = cand[cand["status"] == "downloaded"].reset_index(drop=True)
    if args.places:
        cand = cand[cand["place_id"].isin(args.places.split(","))].reset_index(drop=True)
    print(f"{len(cand)} downloaded candidates", flush=True)

    # 1. reuse or compute frame/photo measurements
    mfile = OUT / "candidate_measures.csv"
    old = pd.read_csv(mfile, dtype=str, keep_default_na=False) if mfile.exists() else pd.DataFrame()
    have = dict(zip(old.get("file", []), old.to_dict("records"))) if len(old) else {}
    todo = [p for p in cand["file"] if p not in have]
    t0 = time.time()
    for i, p in enumerate(todo, 1):
        row = measure(ROOT / p)
        row["file"] = p
        have[p] = row
        if i % 25 == 0:
            pd.DataFrame(list(have.values())).to_csv(mfile, index=False)
            print(f"  measured {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(list(have.values())).to_csv(mfile, index=False)
    meas = pd.DataFrame([have[p] for p in cand["file"]])
    num = ["luma", "contrast", "sharpness", "blur_effect", "person_pct", "face_pct",
           "face_on_person_pct", "close_up_pct", "edge_pct"]
    meas[num] = meas[num].apply(pd.to_numeric)
    cand = pd.concat([cand, meas[[*num, "phash"]].reset_index(drop=True)], axis=1)

    # 2. embeddings
    print("embedding candidates", flush=True)
    me = embed(list(cand["file"]), "megaloc")
    M = np.stack([me[p] for p in cand["file"]]).astype(np.float32)
    ke = embed(list(cand["file"]), "kind")
    Kv = np.stack([ke[p] for p in cand["file"]]).astype(np.float32)
    cand["p_place"] = p_place(Kv)

    # 3. place match against the training references
    m = Matcher()
    R, place = m.R.astype(np.float32), m.place
    uniq = sorted(set(place))
    S = M @ R.T
    sims = {p: S[:, place == p].max(1) for p in uniq}
    best1, best2, best_sim, second_sim = [], [], [], []
    for i in range(len(cand)):
        ranked = sorted(uniq, key=lambda p: sims[p][i], reverse=True)
        best1.append(ranked[0])
        best_sim.append(float(sims[ranked[0]][i]))
        best2.append(ranked[1])
        second_sim.append(float(sims[ranked[1]][i]))
    cand["top1_place"] = best1
    cand["top1_sim"] = np.round(best_sim, 4)
    cand["top2_place"] = best2
    cand["top2_sim"] = np.round(second_sim, 4)
    cand["sim_intended"] = np.round([float(sims[p][i]) if p in sims else np.nan
                                     for i, p in enumerate(cand["place_id"])], 4)
    cand["lead"] = np.round(cand["top1_sim"] - cand["top2_sim"], 4)

    # 4. duplicates against existing local images and each other
    p_old = pd.read_csv(ROOT / "data/work/photo_manifest.csv", dtype=str, keep_default_na=False)
    hashes = list(p_old["phash"])
    for name in ("outputs/metadata_manifest_all.csv", "outputs/metadata_manifest.csv"):
        pth = ROOT / name
        if pth.exists():
            hashes += list(pd.read_csv(pth, dtype=str, keep_default_na=False)["phash"])
    oldh = [imagehash.hex_to_hash(h) for h in hashes if isinstance(h, str) and len(h) == 16]
    dists = []
    for h in cand["phash"]:
        hh = imagehash.hex_to_hash(h)
        dists.append(min((hh - o for o in oldh), default=64))
    cand["min_hash_dist_existing"] = dists
    cand["dup_existing"] = cand["min_hash_dist_existing"] <= SAME_PHOTO_MAX
    # candidate-candidate: keep the row with the higher intended similarity (then sharper)
    cand["_rank"] = cand["sim_intended"].fillna(-1) * 100 + cand["sharpness"].rank(pct=True)
    dup = pd.Series(False, index=cand.index)
    hlist = [imagehash.hex_to_hash(h) for h in cand["phash"]]
    for _, idx in cand.sort_values("_rank", ascending=False).groupby("place_id").groups.items():
        kept = []
        for i in idx:
            if any(hlist[i] - hlist[j] <= SAME_PHOTO_MAX for j in kept):
                dup[i] = True
            else:
                kept.append(i)
    cand["dup_candidate"] = dup

    # 5. decisions
    def why(r):
        if r["p_place"] <= cfg["photos"]["min_place_score"]:
            return "reject", "not_a_place"
        if r["face_on_person_pct"] > f["max_face_pct"]:
            return "reject", "face"
        if r["person_pct"] > f["max_person_pct"]:
            return "reject", "people"
        if r["close_up_pct"] > f["max_close_up_pct"]:
            return "reject", "close_up"
        if r["blur_effect"] > f["blur_effect_max"]:
            return "reject", "blur"
        if r["luma"] < f["black_max_luma"] or r["contrast"] < f["flat_max_contrast"]:
            return "reject", "blank"
        if r["dup_existing"]:
            return "reject", "duplicate_existing"
        if r["dup_candidate"]:
            return "reject", "duplicate_candidate"
        if pd.isna(r["sim_intended"]):
            return "review", "no_references"
        if r["top1_place"] != r["place_id"]:
            if r["sim_intended"] >= cfg["matching"]["confident_min"] and r["top1_sim"] - r["sim_intended"] <= 0.03:
                return "review", "close_second"
            return "reject", "wrong_place"
        if r["top1_sim"] < cfg["matching"]["not_ntu_below"]:
            return "reject", "not_ntu"
        if r["top1_sim"] < cfg["matching"]["confident_min"] or r["lead"] < cfg["matching"]["confident_lead"]:
            return "review", "weak_match"
        return "auto_keep", "confident"

    dec = cand.apply(why, axis=1, result_type="expand")
    cand["decision"], cand["reason"] = dec[0], dec[1]
    cand = cand.drop(columns=["_rank"])
    out = OUT / "candidates_filtered.csv"
    cand.to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
    print("\ndecision:", cand["decision"].value_counts().to_dict())
    print("reason:\n" + cand["reason"].value_counts().to_string())
    print("\nby place (auto_keep / review / reject):")
    print(cand.pivot_table(index="place_id", columns="decision", aggfunc="size", fill_value=0).to_string())

    # 6. contact sheets per place for visual review
    sdir = OUT / "sheets"
    sdir.mkdir(exist_ok=True)
    for pid, g in cand[cand["decision"] != "reject"].groupby("place_id"):
        g = g.sort_values(["decision", "top1_sim"], ascending=[True, False])
        items = [(ROOT / r.file, f"{r.candidate_id[:6]} {r.decision[:3]} s={r.top1_sim:.2f} "
                                 f"in={r.sim_intended:.2f} {r.engine}") for r in g.itertuples()]
        for k in range(0, len(items), 20):
            contact_sheet(items[k:k + 20], sdir / f"{pid}_{k // 20 + 1}.jpg")
    print("sheets in", sdir)


if __name__ == "__main__":
    main()
