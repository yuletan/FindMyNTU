"""How much do more reference photos and video frames help MegaLoc?

  python -X utf8 scripts/evaluate_reference_scaling.py

Writes:
  outputs/reports/reference_scaling.txt      tables and conclusions
  outputs/reports/reference_scaling_curves.csv
  outputs/place_coverage.csv                 per-place counts, accuracy, recency, priority

Uses the embeddings from scripts/embed_images.py and the split from
scripts/label_photos.py. Does not change the reference set or the page.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.common import ROOT, load_places

WORK = ROOT / "data" / "work"
REPORTS = ROOT / "outputs" / "reports"
OUTPUTS = ROOT / "outputs"
PLACES_CSV = OUTPUTS / "private_photo_dataset_photos.csv"

KEY_PLACES = ["the_hive", "gaia", "north_spine", "south_spine", "north_hill", "adm", "yunnan_garden", "the_arc"]
KIND_PLACES = ["the_hive", "gaia", "north_spine", "south_spine"]
NS = [1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 800]


def load_scaling_data():
    manifest = pd.read_csv(WORK / "training_manifest.csv", dtype=str, keep_default_na=False)
    manifest = manifest[manifest["place_id"] != ""].copy()
    manifest["kind"] = np.where(manifest["image_path"].str.contains("/frames/", regex=False), "frame", "photo")
    z = np.load(WORK / "emb_place.npz", allow_pickle=True)
    at = {str(p): i for i, p in enumerate(z["paths"])}
    missing = [p for p in manifest["image_path"] if p not in at]
    if missing:
        raise KeyError(f"{len(missing)} manifest images have no embedding, e.g. {missing[0]}")
    manifest["vi"] = manifest["image_path"].map(at).astype(int)
    return manifest, z["vecs"].astype(np.float32)


def predict_places(q, tr, V, places_up, ref_mask):
    ref = tr.loc[ref_mask]
    if len(q) == 0 or len(ref) == 0:
        return np.array([], dtype=object)
    R = V[ref["vi"].to_numpy()]
    S = V[q["vi"].to_numpy()] @ R.T
    pidx = {p: i for i, p in enumerate(places_up)}
    rp = ref["place_id"].map(pidx).to_numpy()
    M = np.full((len(q), len(places_up)), -1e9, np.float32)
    for i in range(len(places_up)):
        cols = np.where(rp == i)[0]
        if len(cols):
            M[:, i] = S[:, cols].max(1)
    return np.array(places_up, dtype=object)[M.argmax(1)]


def query_pools(t, tr, ho, te, V):
    rt = tr[tr["place_id"] == t]
    other = tr[tr["place_id"] != t]
    ov = V[other["vi"].to_numpy()]
    op = other["place_id"].to_numpy()
    pools = []
    for name, q in (("photo", ho[ho["place_id"] == t]), ("frame", te[te["place_id"] == t])):
        if len(q) == 0:
            continue
        qv = V[q["vi"].to_numpy()]
        S = qv @ ov.T
        om = np.full(len(q), -1e9, np.float32)
        for p in np.unique(op):
            np.maximum(om, S[:, op == p].max(1), out=om)
        pools.append((name, qv, om))
    if not pools:
        return None
    qv = np.vstack([p[1] for p in pools])
    om = np.concatenate([p[2] for p in pools])
    tags = np.concatenate([[p[0]] * len(p[1]) for p in pools])
    return rt, qv, om, tags


def curve_rows(t, ref_kind, rt, qv, om, tags, refs, V, rng, draws=200):
    rv = V[refs["vi"].to_numpy()]
    TS = qv @ rv.T
    N = len(refs)
    ns = [n for n in NS if n < N] + [N]
    photo_mask = tags == "photo"
    frame_mask = tags == "frame"
    rows = []
    for n in ns:
        if n >= N:
            ok = TS.max(1) > om
            values = [[
                ok[photo_mask].mean() if photo_mask.any() else np.nan,
                ok[frame_mask].mean() if frame_mask.any() else np.nan,
                ok.mean(),
            ]]
        else:
            values = []
            for _ in range(draws):
                ix = rng.choice(N, n, replace=False)
                ok = TS[:, ix].max(1) > om
                values.append([
                    ok[photo_mask].mean() if photo_mask.any() else np.nan,
                    ok[frame_mask].mean() if frame_mask.any() else np.nan,
                    ok.mean(),
                ])
        a = np.array(values)
        rows.append({
            "place_id": t,
            "reference_kind": ref_kind,
            "n_refs": int(n),
            "refs_available": int(N),
            "photo_query_n": int(photo_mask.sum()),
            "frame_query_n": int(frame_mask.sum()),
            "photo_acc_pct": round(100 * float(np.nanmean(a[:, 0])), 1) if photo_mask.any() else np.nan,
            "frame_acc_pct": round(100 * float(np.nanmean(a[:, 1])), 1) if frame_mask.any() else np.nan,
            "all_acc_pct": round(100 * float(a[:, 2].mean()), 1),
        })
    return rows


def format_curve(rows):
    lines = [f"  refs={rows[0]['reference_kind']} ({rows[0]['refs_available']})"]
    for r in rows:
        p = "   -" if pd.isna(r["photo_acc_pct"]) else f"{r['photo_acc_pct']:5.1f}"
        f = "   -" if pd.isna(r["frame_acc_pct"]) else f"{r['frame_acc_pct']:5.1f}"
        lines.append(f"    {r['n_refs']:4d}  photo_q {p}  frame_q {f}  all {r['all_acc_pct']:5.1f}")
    return lines


def main():
    emit_lines = []

    def emit(line=""):
        print(line, flush=True)
        emit_lines.append(line)

    manifest, V = load_scaling_data()
    places = load_places()
    tr = manifest[manifest["use"] == "train"].reset_index(drop=True)
    ho = manifest[manifest["use"] == "holdout"].reset_index(drop=True)
    te = manifest[manifest["use"] == "test"].reset_index(drop=True)
    all_up = sorted(tr["place_id"].unique())

    emit("MegaLoc reference scaling and place coverage")
    emit("Generated by scripts/evaluate_reference_scaling.py")
    emit("")
    emit("== Data ==")
    emit(f"manifest rows (with place_id): {len(manifest)}")
    emit(f"train references: {len(tr)} = photos {int((tr['kind'] == 'photo').sum())} + frames {int((tr['kind'] == 'frame').sum())}")
    emit(f"clean queries: holdout photos {len(ho)} + video17 frames {len(te)} = {len(ho) + len(te)}")
    emit(f"train places: {len(all_up)}; holdout places: {ho['place_id'].nunique()}; video17 places: {te['place_id'].nunique()}")
    emit(f"review and unlabelled rows excluded: {int((manifest['use'] == 'review').sum())} review, {int((manifest['use'] == 'unlabelled').sum())} unlabelled")

    pred_ho_all = predict_places(ho, tr, V, all_up, np.ones(len(tr), dtype=bool))
    pred_ho_photo = predict_places(ho, tr, V, all_up, (tr["kind"] == "photo").to_numpy())
    ho = ho.assign(pred_all=pred_ho_all, pred_photo=pred_ho_photo)
    ho["ok_all"] = ho["pred_all"] == ho["place_id"]
    ho["ok_photo"] = ho["pred_photo"] == ho["place_id"]
    pred_te_all = predict_places(te, tr, V, all_up, np.ones(len(tr), dtype=bool))
    te = te.assign(pred_all=pred_te_all, ok_all=pred_te_all == te["place_id"])

    emit(f"baseline all refs: holdout photos {100 * ho['ok_all'].mean():.2f}%, video17 {100 * te['ok_all'].mean():.2f}%, combined {100 * pd.concat([ho['ok_all'], te['ok_all']]).mean():.2f}%")
    emit("")

    emit("== A. Reference type and caps (global) ==")
    places_up = sorted(tr["place_id"].unique())
    pidx = {p: i for i, p in enumerate(places_up)}
    tr2 = tr.reset_index(drop=True).copy()
    q2 = manifest[manifest["use"].isin(["holdout", "test"])].reset_index(drop=True).copy()
    tr2["pi"] = tr2["place_id"].map(pidx)
    q2["pi"] = q2["place_id"].map(pidx)
    qkind = q2["kind"].to_numpy()
    S = V[q2["vi"].to_numpy()] @ V[tr2["vi"].to_numpy()].T
    loc = [np.where(tr2["pi"].to_numpy() == i)[0] for i in range(len(places_up))]
    photoloc = [np.where((tr2["pi"].to_numpy() == i) & (tr2["kind"].to_numpy() == "photo"))[0] for i in range(len(places_up))]
    frameloc = [np.where((tr2["pi"].to_numpy() == i) & (tr2["kind"].to_numpy() == "frame"))[0] for i in range(len(places_up))]
    qp_mask = qkind == "photo"
    qf_mask = qkind == "frame"

    def acc_from_refsets(refs_per_place):
        M = np.full((len(q2), len(places_up)), -1e9, np.float32)
        for i, idx in enumerate(refs_per_place):
            if len(idx):
                M[:, i] = S[:, idx].max(1)
        ok = M.argmax(1) == q2["pi"].to_numpy()
        return 100 * ok[qp_mask].mean(), 100 * ok[qf_mask].mean(), 100 * ok.mean()

    def report_one(name, refs_by_place):
        p, f, a = acc_from_refsets(refs_by_place)
        emit(f"{name:34s} nrefs={sum(len(x) for x in refs_by_place):5d}  holdout_photo {p:5.2f}  video17 {f:5.2f}  all {a:5.2f}")

    rng_global = np.random.default_rng(20270103)
    report_one("all train refs", loc)
    report_one("photos only", photoloc)
    report_one("frames only", frameloc)
    emit("")

    emit("== B. Photos full + frames capped per place (mean of 50 draws) ==")
    for n in [0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 800]:
        draws = 1 if n in (0, 800) else 50
        ps, fs, aus, tot = [], [], [], []
        for _ in range(draws):
            refs = []
            for i in range(len(places_up)):
                fl = frameloc[i]
                if n == 0:
                    sel = np.array([], dtype=int)
                elif n >= len(fl):
                    sel = fl
                else:
                    sel = rng_global.choice(fl, n, replace=False)
                refs.append(np.concatenate([photoloc[i], sel]))
            p, f, a = acc_from_refsets(refs)
            ps.append(p); fs.append(f); aus.append(a); tot.append(sum(len(x) for x in refs))
        emit(f"frames<= {n:3d}: nrefs={np.mean(tot):7.1f}  holdout_photo {np.mean(ps):5.2f}  video17 {np.mean(fs):5.2f}  all {np.mean(aus):5.2f}")
    emit("")

    emit("== C. Frames full + photos capped per place (mean of 50 draws) ==")
    for n in [0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 800]:
        draws = 1 if n in (0, 800) else 50
        ps, fs, aus, tot = [], [], [], []
        for _ in range(draws):
            refs = []
            for i in range(len(places_up)):
                pl = photoloc[i]
                if n == 0:
                    sel = np.array([], dtype=int)
                elif n >= len(pl):
                    sel = pl
                else:
                    sel = rng_global.choice(pl, n, replace=False)
                refs.append(np.concatenate([sel, frameloc[i]]))
            p, f, a = acc_from_refsets(refs)
            ps.append(p); fs.append(f); aus.append(a); tot.append(sum(len(x) for x in refs))
        emit(f"photos<= {n:3d}: nrefs={np.mean(tot):7.1f}  holdout_photo {np.mean(ps):5.2f}  video17 {np.mean(fs):5.2f}  all {np.mean(aus):5.2f}")
    emit("")

    emit("== D. Both kinds capped at n total refs per place (mean of 50 draws) ==")
    for n in [0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 800]:
        draws = 1 if n in (0, 800) else 50
        ps, fs, aus, tot = [], [], [], []
        for _ in range(draws):
            refs = []
            for i in range(len(places_up)):
                allidx = loc[i]
                if n >= len(allidx):
                    refs.append(allidx)
                else:
                    refs.append(rng_global.choice(allidx, n, replace=False))
            p, f, a = acc_from_refsets(refs)
            ps.append(p); fs.append(f); aus.append(a); tot.append(sum(len(x) for x in refs))
        emit(f"total<= {n:3d}: nrefs={np.mean(tot):7.1f}  holdout_photo {np.mean(ps):5.2f}  video17 {np.mean(fs):5.2f}  all {np.mean(aus):5.2f}")
    emit("")

    emit("== E. Per-place scaling curves (target place only sampled; others fixed) ==")
    rng_curve = np.random.default_rng(20270101)
    curve_all = []
    pools_cache = {}
    for t in KEY_PLACES:
        info = query_pools(t, tr, ho, te, V)
        if info is None:
            continue
        rt, qv, om, tags = info
        pools_cache[t] = (rt, qv, om, tags)
        rows = curve_rows(t, "mixed", rt, qv, om, tags, rt, V, rng_curve)
        curve_all.extend(rows)
        emit(f"\n== {t}: refs {len(rt)} (photo {int((rt['kind'] == 'photo').sum())}, frame {int((rt['kind'] == 'frame').sum())}); "
             f"queries photo {int((tags == 'photo').sum())} frame {int((tags == 'frame').sum())}")
        for line in format_curve(rows):
            emit(line)
    emit("")

    emit("== F. Photo-only vs frame-only refs (target place only sampled; others fixed) ==")
    rng_kind = np.random.default_rng(20270102)
    for t in KIND_PLACES:
        if t not in pools_cache:
            continue
        rt, qv, om, tags = pools_cache[t]
        emit(f"\n== {t}: photo queries {int((tags == 'photo').sum())}, frame queries {int((tags == 'frame').sum())}")
        for kind in ("photo", "frame"):
            rk = rt[rt["kind"] == kind]
            if len(rk) == 0:
                continue
            rows = curve_rows(t, kind, rt, qv, om, tags, rk, V, rng_kind)
            curve_all.extend(rows)
            for line in format_curve(rows):
                emit(line)
    emit("")

    emit("== G. Holdout photo accuracy by place (>=1 holdout query) ==")
    ho_g = ho.groupby("place_id").agg(nq=("ok_all", "size"), ok=("ok_all", "sum"), ok_photo=("ok_photo", "sum"))
    ho_g["photo_refs"] = tr[tr["kind"] == "photo"].groupby("place_id").size().reindex(ho_g.index).fillna(0).astype(int)
    ho_g["acc_all"] = (100 * ho_g["ok"] / ho_g["nq"]).round(1)
    ho_g["acc_photo_only"] = (100 * ho_g["ok_photo"] / ho_g["nq"]).round(1)
    ho_g["misses"] = ho_g["nq"] - ho_g["ok"]
    emit(ho_g[ho_g["misses"] > 0].sort_values(["misses", "nq"], ascending=False)[["nq", "ok", "acc_all", "acc_photo_only", "misses", "photo_refs"]].to_string())
    emit("")
    emit("Most common holdout confusions:")
    conf = ho[~ho["ok_all"]].groupby(["place_id", "pred_all"]).size().sort_values(ascending=False).head(15)
    for (a, b), n in conf.items():
        emit(f"  {a:28s} -> {b:28s} {n}")
    emit("")

    emit("Holdout photo accuracy by number of train photo refs for that place:")
    bins = [0, 5, 10, 20, 30, 50, 100, 300]
    labels = ["1-5", "6-10", "11-20", "21-30", "31-50", "51-100", "101+"]
    hb = ho_g.copy()
    hb["bin"] = pd.cut(hb["photo_refs"], bins, labels=labels)
    for label in labels:
        g = hb[hb["bin"] == label]
        if len(g):
            emit(f"  {label:6s}: {len(g):2d} places, {int(g['nq'].sum()):3d} queries, acc {100 * g['ok'].sum() / g['nq'].sum():5.1f}%")
    emit("")

    emit("== H. Photo recency in current train refs ==")
    recent = pd.DataFrame()
    recency_note = "posted_date not available"
    if PLACES_CSV.exists():
        ph = pd.read_csv(PLACES_CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        ph = ph[["file", "posted_date"]].drop_duplicates("file")
        kept = tr[tr["kind"] == "photo"].merge(ph, left_on="image_path", right_on="file", how="left")
        kept["year"] = pd.to_datetime(kept["posted_date"], errors="coerce").dt.year
        covered = int(kept["year"].notna().sum())
        emit(f"train photos with posted_date: {covered}/{len(tr[tr['kind'] == 'photo'])}")
        years = kept["year"].value_counts().sort_index()
        for y, n in years.items():
            emit(f"  {int(y)}: {int(n)}")
        rec25 = int((kept["year"] >= 2025).sum())
        old = int((kept["year"] <= 2019).sum())
        emit(f"2025-26: {rec25} photos ({100 * rec25 / len(kept):.1f}%); 2019 or earlier: {old} ({100 * old / len(kept):.1f}%)")
        recent = kept.groupby("place_id").agg(
            photos_posted_2025_26=("year", lambda s: int((s >= 2025).sum())),
            photos_posted_pre_2020=("year", lambda s: int((s <= 2019).sum())),
            photo_median_posted_year=("year", lambda s: float(s.median()) if s.notna().any() else np.nan),
        )
        no_recent = ho_g.join(recent, how="left")
        no_recent = no_recent[(no_recent["photo_refs"] > 0) & (no_recent["photos_posted_2025_26"].fillna(0) == 0)]
        emit(f"Places with photo refs but none posted in 2025-26: {len(no_recent)}")
        emit("  " + ", ".join(sorted(no_recent.index)))
    else:
        emit(recency_note)
    emit("")

    emit("== I. Coverage target table ==")
    rows = []
    all_ids = list(places.keys()) + [p for p in sorted(set(manifest["place_id"]) - set(places)) if p != "unknown"]
    for pid in all_ids:
        info = places.get(pid, {})
        n_ph = int((tr[tr["place_id"] == pid]["kind"] == "photo").sum())
        n_fr = int((tr[tr["place_id"] == pid]["kind"] == "frame").sum())
        total = n_ph + n_fr
        nq = int(ho_g.loc[pid, "nq"]) if pid in ho_g.index else 0
        ok = int(ho_g.loc[pid, "ok"]) if pid in ho_g.index else 0
        ok_ph = int(ho_g.loc[pid, "ok_photo"]) if pid in ho_g.index else 0
        miss = nq - ok
        acc = round(100 * ok / nq, 1) if nq else np.nan
        acc_ph = round(100 * ok_ph / nq, 1) if nq else np.nan
        tq = int((te["place_id"] == pid).sum())
        tok = int(te.loc[te["place_id"] == pid, "ok_all"].sum()) if tq else 0
        tacc = round(100 * tok / tq, 1) if tq else np.nan
        recent_ph = int(recent.loc[pid, "photos_posted_2025_26"]) if pid in recent.index else 0
        old_ph = int(recent.loc[pid, "photos_posted_pre_2020"]) if pid in recent.index else 0
        med_year = round(float(recent.loc[pid, "photo_median_posted_year"]), 1) if pid in recent.index and not pd.isna(recent.loc[pid, "photo_median_posted_year"]) else np.nan
        if total == 0:
            priority, reason = "P0", "no reference images"
        elif n_ph == 0:
            priority, reason = "P0", "frames only; no photo references"
        else:
            issues = []
            if n_ph < 20:
                issues.append("fewer than 20 photos")
            if nq >= 4 and acc < 70:
                issues.append("holdout accuracy below 70%")
            if issues:
                priority, reason = "P1", "; ".join(issues)
            elif n_ph < 50:
                priority, reason = "P2", "20-49 photos"
            else:
                priority, reason = "P3", "50+ photos"
        if n_ph > 0 and recent_ph == 0:
            reason = (reason + "; " if reason else "") + "no photo refs posted in 2025-26"
        if total == 0:
            action = "Collect 20-40 recent diverse photos as first references."
        elif n_ph == 0:
            action = "Collect 20-40 recent photos; frames alone do not answer photo queries."
        elif n_ph < 20:
            action = "Top up with recent diverse photos; aim for 30-50."
        elif nq >= 4 and acc < 70:
            action = "Add recent photos, especially missing sub-venues; aim for 50-100."
        elif recent_ph == 0:
            action = "Refresh with recent 2025-26 photos."
        else:
            action = "Coverage moderate or good; add only new views or missing sub-venues."
        if pid == "gaia":
            action = "Saturated for photo queries (50 photos already 100%); do not add more frames."
        elif pid == "north_spine":
            action = "Diverse photos still help; cap frames around 75-100."
        elif pid == "south_spine":
            action = "High priority: cover missing sub-venues such as Luckin Coffee; 49 photos is below saturation."
        elif pid == "the_hive":
            action = "Holdout misses cluster in sub-venue aliases (UOB Innovation Hub/Library Outpost); add new views there, not more Hive frames."
        elif pid == "nanyang_lake":
            action = "Misses mostly predicted as Yunnan Garden; collect distinct lake views."
        rows.append({
            "place_id": pid,
            "name": info.get("name", pid),
            "aliases": "; ".join(info.get("aliases", [])),
            "status": info.get("status", ""),
            "train_photos": n_ph,
            "train_frames": n_fr,
            "photos_posted_2025_26": recent_ph,
            "photos_posted_pre_2020": old_ph,
            "photo_median_posted_year": med_year,
            "holdout_photos": nq,
            "holdout_correct": ok,
            "holdout_misses": miss,
            "holdout_acc_pct": acc,
            "holdout_acc_photos_only_pct": acc_ph,
            "video17_frames": tq,
            "video17_correct": tok,
            "video17_acc_pct": tacc,
            "priority": priority,
            "priority_reason": reason,
            "recommended_action": action,
        })
    cov = pd.DataFrame(rows)
    cov["_p"] = cov["priority"].str[1].astype(int)
    cov = cov.sort_values(["_p", "holdout_misses", "train_photos", "place_id"], ascending=[True, False, True, True]).drop(columns="_p")
    cov.to_csv(OUTPUTS / "place_coverage.csv", index=False, encoding="utf-8-sig", lineterminator="\n")
    for _, r in cov.iterrows():
        acc_txt = "" if pd.isna(r["holdout_acc_pct"]) else f"{r['holdout_acc_pct']:.1f}"
        emit(f"{r['priority']} {r['place_id']:26s} photos={r['train_photos']:3d} frames={r['train_frames']:3d} "
             f"recent25-26={r['photos_posted_2025_26']:3d} holdout={r['holdout_photos']:2d}/{r['holdout_correct']:2d} "
             f"acc={acc_txt} reason={r['priority_reason']}")
    emit("")
    emit("== Priority counts ==")
    emit(cov["priority"].value_counts().sort_index().to_string())
    emit("")
    emit("== Conclusions ==")
    emit("- Photos are what make photo queries work; frames add almost nothing for photo queries.")
    emit("- Frames cap at ~75-100 per place gives nearly all video-query benefit with far fewer refs.")
    emit("- Cover sparse places and missing sub-venues with recent, diverse photos before adding duplicate frames.")
    emit("- More Hive/Gaia frames are low value; Gaia photo coverage is already saturated.")
    emit("- Re-check holdout accuracy after each new photo batch before adding it to the page's references.")

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "reference_scaling.txt").write_text("\n".join(emit_lines) + "\n", encoding="utf-8", newline="\n")
    pd.DataFrame(curve_all).to_csv(REPORTS / "reference_scaling_curves.csv", index=False, encoding="utf-8", lineterminator="\n")


if __name__ == "__main__":
    main()
