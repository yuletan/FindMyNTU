"""The second look (v2.1): match small squares of the photo with the reference photos of the closest places.

One vector per photo mixes up places with the same general look. Here the photo is cut into 23 x 23 squares. A square
matches when it and a square of the reference photo are each other's closest, and similar enough. Squares the model finds
useless for recognising a place (sky, road, trees) count less. Nothing is trained.
"""
import numpy as np

from .matching import WORK

SQUARES, LENGTH = 529, 768
PATHS, VECTORS = WORK / "square_paths.npy", WORK / "squares.npy"      # written by scripts/embed_squares.py


def squares(model, x):
    """Input tensor of photos -> (vector of each photo, vectors of its squares, usefulness of its squares 0-1)."""
    import sys
    import torch
    import torch.nn.functional as F
    agg = model.aggregator.agg
    match = sys.modules[type(agg).__module__].get_matching_probs
    with torch.inference_mode():
        f, c = model.backbone(x)
        useful = torch.exp(match(agg.score(f).flatten(2), agg.dust_bin, 3))[:, :-1].sum(1)
        vec = F.normalize(model.aggregator((f, c)), dim=1)
        return vec.numpy(), F.normalize(f.flatten(2), dim=1).transpose(1, 2).numpy(), useful.numpy()


def match_score(sim, useful, least):
    """sim: (squares of the photo, squares of one reference photo). Sum of the usefulness of the matched squares."""
    there, back = sim.argmax(1), sim.argmax(0)
    i = np.arange(len(sim))
    return float(useful[(back[there] == i) & (sim[i, there] > least)].sum())


class Details:
    def __init__(self, paths):
        """paths: the reference photos, in the matcher's order."""
        if not VECTORS.exists():
            raise SystemExit("Run scripts/embed_squares.py first, or set matching: version: v2 in config.yaml.")
        at = {str(p): i for i, p in enumerate(np.load(PATHS))}
        missing = [p for p in paths if p not in at]
        if missing:
            raise SystemExit(f"{len(missing)} reference photos have no squares yet. Run scripts/embed_squares.py.")
        self.rows, self.all = [at[p] for p in paths], np.load(VECTORS, mmap_mode="r")

    def scores(self, tokens, useful, found, cfg, also=()):
        """found: Matcher.top() with every place, best first. Returns {place: overall score + detail score}.

        also: places named by the text in the photo; they get a second look too.
        """
        import torch
        out = {p: s for p, s, _ in found}
        look = [x for n, x in enumerate(found) if n < cfg["detail_places"] or x[0] in also]
        ids = [(p, i) for p, _, hits in look for i, _ in hits[:cfg["detail_photos"]]]
        ref = torch.from_numpy(np.stack([self.all[self.rows[i]] for _, i in ids]).astype(np.float32))
        sims = torch.matmul(torch.from_numpy(tokens), ref.transpose(1, 2)).numpy()
        best = {}
        for (p, _), sim in zip(ids, sims):
            best[p] = max(best.get(p, 0.0), match_score(sim, useful, cfg["detail_min_similarity"]))
        return {p: s + cfg["detail_weight"] * float(np.log1p(best.get(p, 0.0))) for p, s in out.items()}


def detail_cfg(cfg):
    """The cutoffs for scores that include the details, under the names the verdict uses."""
    return cfg | cfg["with_details"]
