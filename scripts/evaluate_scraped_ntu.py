"""Estimate the effect of the scraped NTU images on MegaLoc retrieval.

  python -X utf8 scripts/evaluate_scraped_ntu.py

Compares the existing train references with the same references plus a curated or inclusive
subset of scraped candidates, on the held-back photos, video 17 and the non-NTU proxy set.
Writes selected_*.csv, impact_eval.txt and changed-query CSVs under data/scraped_ntu/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data/work"
OUT = ROOT / "data/scraped_ntu"
sys.path.insert(0, str(ROOT / "src"))
from pipeline.common import load_config  # noqa: E402

cfg = load_config()["matching"]

f = pd.read_csv(OUT / "candidates_filtered.csv", dtype=str, keep_default_na=False)
z = np.load(WORK / "emb_place.npz")
at = {str(p): i for i, p in enumerate(z["paths"])}
vecs = z["vecs"].astype(np.float32)
df = pd.read_csv(WORK / "training_manifest.csv", dtype=str, keep_default_na=False)
train = df[df["use"] == "train"].reset_index(drop=True)
Q = {}
for use in ("holdout", "test"):
    q = df[(df["use"] == use) & df["place_id"].isin(set(train.place_id))].reset_index(drop=True)
    Q[use] = (q, vecs[[at[p] for p in q.image_path]])

NV = np.load(WORK / "emb_non_ntu.npz")["vecs"].astype(np.float32)
NT_TEST = None
_nt_test_cache = OUT / "emb_non_ntu_test_megaloc.npz"
if _nt_test_cache.exists():
    NT_TEST = np.load(_nt_test_cache)["vecs"].astype(np.float32)

me = np.load(OUT / "emb_megaloc.npz")
mvec = {str(p): v.astype(np.float32) for p, v in zip(me["paths"], me["vecs"])}
f["_vec_ok"] = f["file"].isin(mvec)

curated_ids = {
    "e82988bb510c030b", "3bacbd11f17d4b8c",
    "da1d9c401faab40b", "e5de6f11abaaa2b9", "120aae12b358cc6c",
    "20829fc05338bbb3",
    "926cdda50e67b303", "1379085312175b3e",
    "6dc0b75b819a52be",
    "809240a2137e914b",
    "e84db4ca29397d84", "7171879d2cdd89d5",
    "add78026c8eefe96",
    "427d42acde524663", "c0844d1f56f74cc8", "c56063c439b5cd2f",
    "360794e002bd6f82", "d1fa1c286cc507e7",
    "c9fe9f06bb5cd7ac",
    "3fceede2a46596a0", "82bce590c3588440",
    "5f547e6834d03f8f", "cad2cf4fa46e924a",
    "59f8aa13f423345c", "9fc702479f001103",
    "b21a174c4fce2973", "35f0b5ceea972fa2", "45b3e000c1e0e844",
    "2271d6abd157b6bb", "04aadd1d071e939d",
    "989915abf11d57a4", "cf00c09b261d7ed7", "b196f74a38569f0b",
    "667f094540294674",
    "2baf131fdba1a2b3", "dc248a12cff24793", "839bba1f24ab4517",
    "6978104a458fc655",
    "59aeb14455ff7b49",
    "dfe367f51ebc5323", "847b8f20616bf75b", "26a4ab4f3b37ef9f", "a90511750dc0afcd",
    "c36b98723455cdd7",
    "74e449cc5fbb022c",
    "3046f457bc84de68",
    "9496172797214cc5",
    "cd22dc7e32a42884",
}
F = f[f.decision.isin(["auto_keep", "review"])].copy()
cur = F[F.candidate_id.isin(curated_ids)]

bad_auto = {"1f21e793996a5b81", "d5294cf5e16a2ec0", "106bd1a41b165423",
            "08b7f6cdfa997f1e", "4c9a9604c5fc61ab"}
off = F[(F.engine == "official")
        & (~F.title.str.contains("floorplan|layout", case=False, regex=True))
        & (~((F.place_id == "hall_9") & F.file.str.contains("hall-8-pantry")))]
bao = F[(F.engine != "official") & (F.decision == "auto_keep") & (~F.candidate_id.isin(bad_auto))]
inc = pd.concat([off, bao]).drop_duplicates("candidate_id")


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


_log = (OUT / "impact_eval.txt").open("w", encoding="utf-8")
sys.stdout = _Tee(sys.stdout, _log)

print(f"curated: {len(cur)} rows, {cur.place_id.nunique()} places; missing vecs {int((~cur._vec_ok).sum())}")
print(f"inclusive: {len(inc)} rows, {inc.place_id.nunique()} places; missing vecs {int((~inc._vec_ok).sum())}")
cols = ["candidate_id", "place_id", "engine", "decision", "file", "title"]
cur[cols].to_csv(OUT / "selected_curated.csv", index=False, lineterminator="\n")
inc[cols].to_csv(OUT / "selected_inclusive.csv", index=False, lineterminator="\n")


def eval_refs(extra):
    R = vecs[[at[p] for p in train.image_path]].copy()
    rp = train.place_id.to_numpy()
    if extra is not None and len(extra):
        R = np.vstack([R, np.stack([mvec[p] for p in extra.file]).astype(np.float32)])
        rp = np.concatenate([rp, extra.place_id.to_numpy()])
    uniq = np.array(sorted(set(rp)))
    groups = [np.where(rp == u)[0] for u in uniq]
    res = {}
    for name, (q, QV) in Q.items():
        S = QV @ R.T
        P = np.stack([S[:, g].max(1) for g in groups], axis=1)
        order = np.argsort(-P, axis=1)
        top = uniq[order[:, :3]]
        p1, p3 = top[:, 0], top[:, :3]
        right = p1 == q.place_id.to_numpy()
        in3 = (p3 == q.place_id.to_numpy()[:, None]).any(1)
        s1 = P[np.arange(len(q)), order[:, 0]]
        s2 = P[np.arange(len(q)), order[:, 1]]
        res[name] = dict(q=q, top1=p1, top3=p3, right=right, in3=in3, s1=s1, s2=s2,
                         confident=(s1 >= cfg["confident_min"]) & ((s1 - s2) >= cfg["confident_lead"]),
                         not_ntu=s1 < cfg["not_ntu_below"])
    def non_ntu_metrics(V):
        S = V @ R.T
        P1 = S.max(1)
        second = np.partition(S, -2, axis=1)[:, -2]
        return dict(
            n=len(V),
            confident=((P1 >= cfg["confident_min"]) & ((P1 - second) >= cfg["confident_lead"])).mean(),
            not_ntu=(P1 < cfg["not_ntu_below"]).mean(),
            mean_top=P1.mean(),
        )

    res["non_ntu"] = non_ntu_metrics(NV)
    if NT_TEST is not None:
        res["non_ntu_test"] = non_ntu_metrics(NT_TEST)
    return res


def summarize(res, label):
    print(f"\n== {label} ==")
    for name in ("holdout", "test"):
        r = res[name]
        sure = r["confident"]
        cr = f"{r['right'][sure].mean():.1%}" if sure.any() else "n/a"
        print(f"  {name}: n={len(r['q'])} first_right={r['right'].mean():.1%} top3={r['in3'].mean():.1%} "
              f"confident={sure.mean():.1%} confident_right={cr} "
              f"confident_wrong={int((sure & ~r['right']).sum())} not_ntu={r['not_ntu'].mean():.1%}")
    for key, label in (("non_ntu", "choose proxy"), ("non_ntu_test", "test set")):
        if key not in res:
            continue
        nn = res[key]
        print(f"  non_ntu ({label}, n={nn['n']}): confident={nn['confident']:.1%} "
              f"not_ntu={nn['not_ntu']:.1%} mean_top={nn['mean_top']:.3f}")


base = eval_refs(None)
summarize(base, "baseline (existing train)")
runs = {"baseline": base}
for label, extra in (("curated", cur), ("inclusive", inc)):
    r = eval_refs(extra)
    runs[label] = r
    summarize(r, label)
    for name in ("holdout", "test"):
        b, n = base[name], r[name]
        gained = (~b["right"]) & n["right"]
        lost = b["right"] & (~n["right"])
        aff = b["q"].place_id.isin(set(extra.place_id)).to_numpy()
        print(f"  [{label}/{name}] gained={int(gained.sum())} lost={int(lost.sum())} net={int(gained.sum() - lost.sum())}; "
              f"affected queries={int(aff.sum())}: first_right {b['right'][aff].mean():.1%} -> {n['right'][aff].mean():.1%}, "
              f"top3 {b['in3'][aff].mean():.1%} -> {n['in3'][aff].mean():.1%}; "
              f"confident_wrong {int((b['confident'] & ~b['right']).sum())} -> {int((n['confident'] & ~n['right']).sum())}")
        if gained.any():
            print("    gained:", b["q"].loc[gained, "place_id"].value_counts().to_dict())
        if lost.any():
            print("    lost:", b["q"].loc[lost, "place_id"].value_counts().to_dict())
        gq = b["q"].loc[gained, ["image_path", "place_id"]].assign(
            new_answer=n["top1"][gained], new_top3=[" ".join(x) for x in n["top3"][gained]])
        lq = b["q"].loc[lost, ["image_path", "place_id"]].assign(
            old_answer=b["top1"][lost], old_top3=[" ".join(x) for x in b["top3"][lost]], new_answer=n["top1"][lost])
        gq.to_csv(OUT / f"impact_{label}_{name}_gained.csv", index=False)
        lq.to_csv(OUT / f"impact_{label}_{name}_lost.csv", index=False)

cnt = train.place_id.value_counts().to_dict()
print("\n== sparse (<10 train images) query subsets ==")
for name in ("holdout", "test"):
    for label in ("baseline", "curated", "inclusive"):
        r = runs[label][name]
        q = r["q"]
        sparse = q.place_id.map(lambda p: cnt.get(p, 0) < 10).to_numpy()
        if sparse.any():
            print(f"  {name}/{label}: sparse queries={int(sparse.sum())} places={q.loc[sparse, 'place_id'].nunique()} "
                  f"first_right={r['right'][sparse].mean():.1%} top3={r['in3'][sparse].mean():.1%}")
        else:
            print(f"  {name}/{label}: sparse queries=0")
    b, c = base[name], runs["curated"][name]
    changed = b["top1"] != c["top1"]
    print(f"  {name}/curated: top1 changed on {int(changed.sum())} queries "
          f"({int(((~b['right']) & c['right']).sum())} right, {int((b['right'] & (~c['right'])).sum())} wrong), "
          f"top3 changed on {int((b['top3'] != c['top3']).any(1).sum())}")
