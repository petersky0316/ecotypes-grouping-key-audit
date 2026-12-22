"""Equal leakage, unequal detectability: how the key broke decides whether you can see it.

Fragmentation of a grouping key leaks a plant in two ways that a model cannot tell apart but a
content-duplicate detector can:

  COPY     the same frame is shipped twice under the two keys   -> exact dedup fires
  DISTINCT the two keys carry different frames of one plant     -> exact dedup is blind

If the two routes inflate the metric by a similar amount while detectability differs by ~100
percentage points, a duplicate scan cannot certify a split and only an identity census generalises.
The real tables are a COPY case (333 byte-identical cross-side pairs), which is why dedup happens
to work there.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sim_keys import MODELS, calibrate, make_data  # noqa: E402

OUT = HERE / "out"
RATES = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def fragment(plant, batch, q, seed):
    """Keys plus the *hit set* of fragmented plants, so the copy route hits the same plants."""
    rng = np.random.default_rng(seed)
    plants = np.unique(plant)
    hit = {int(p) for p in rng.choice(plants, size=int(round(q * len(plants))), replace=False)}
    keys = plant.astype(object).copy()
    for i, p in enumerate(plant):
        if int(p) in hit and batch[i] == 1:
            keys[i] = f"{p}#drift"
    return keys.astype(str), hit


def side_labels(y, keys):
    side = np.zeros(len(y), dtype=int)
    for k, (_, te) in enumerate(GroupKFold(5).split(np.zeros((len(y), 1)), y, keys)):
        side[te] = k
    return side


def exact_duplicates_across_sides(X, keys, side):
    """Byte-identical feature rows landing on two sides of the split (no filenames used)."""
    X = np.ascontiguousarray(X)
    rows_as_bytes = X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()
    _, inv = np.unique(rows_as_bytes, return_inverse=True)
    inv = np.asarray(inv).ravel()
    t = pd.DataFrame({"g": inv, "s": side, "k": keys})
    bad = t.groupby("g")["s"].nunique().pipe(lambda s: s[s > 1]).index
    m = t["g"].isin(bad).to_numpy()
    return set(t.loc[m, "k"]), int(t.groupby("g").size()[bad].sum() - (bad.size))


def tolerance_duplicates_across_sides(X, keys, side, ref=0):
    """A threshold a user can pick without ground truth: median within-reference NN distance."""
    p, q = np.flatnonzero(side == ref), np.flatnonzero(side != ref)
    tree = NearestNeighbors(n_neighbors=2).fit(X[p])
    eps = float(np.median(tree.kneighbors(X[p])[0][:, 1]))
    hit1, idx = NearestNeighbors(n_neighbors=1).fit(X[p]).kneighbors(X[q])
    keep = hit1[:, 0] <= eps
    flagged = set(keys[q][keep]) | set(keys[p][idx[:, 0][keep]])
    return flagged, eps


def score_split(X, y, keys, mk, seed):
    f1s = []
    for tr, te in GroupKFold(5).split(X, y, keys):
        m = mk(seed)
        m.fit(X[tr], y[tr])
        f1s.append(f1_score(y[te], m.predict(X[te]), average="macro", zero_division=0))
    return float(np.mean(f1s))


def main():
    rows = []
    for d in (9, 64):
        for tau in (1.0, 2.0):
            for mname, mk in MODELS.items():
                sep, gap = calibrate(mk, d, tau, 0.30)
                if sep is None or gap > 0.12:
                    print(f"skip d={d} tau={tau} {mname} (gap {gap:.3f})")
                    continue
                base_f1 = None
                for mode in ("distinct", "copy"):
                    for q in RATES:
                        f1s, ex, tol, gt_n, eps_l = ([] for _ in range(5))
                        for seed in (0, 1, 2):
                            X, y, plant, batch = make_data(d, tau, sep, seed)
                            keys, hit = fragment(plant, batch, q, seed)
                            if mode == "copy":
                                X = X.copy()
                                for p in hit:
                                    idx = np.flatnonzero(plant == p)
                                    b0 = idx[batch[idx] == 0]
                                    if not len(b0):
                                        continue
                                    for n, i in enumerate(idx[batch[idx] == 1]):
                                        X[i] = X[b0[n % len(b0)]]
                            f1s.append(score_split(X, y, keys, mk, seed))
                            if mname == "RF_highcap":
                                side = side_labels(y, keys)
                                # a key never straddles folds (GroupKFold guarantees it), so the
                                # leaking unit is the plant, and detector hits must be mapped back
                                g = pd.DataFrame({"p": plant, "s": side}).groupby("p")["s"].nunique()
                                gt = {int(x) for x in g[g > 1].index}
                                k2p = {}
                                for k, pp in zip(keys, plant):
                                    k2p.setdefault(k, int(pp))
                                e, _ = exact_duplicates_across_sides(X, keys, side)
                                tl, eps = tolerance_duplicates_across_sides(X, keys, side)
                                ef = {k2p[k] for k in e}
                                tf = {k2p[k] for k in tl}
                                ex.append(len(ef & gt) / max(len(gt), 1) * 100)
                                tol.append(len(tf & gt) / max(len(gt), 1) * 100)
                                gt_n.append(len(gt))
                                eps_l.append(eps)
                        if q == 0.0:
                            base_f1 = float(np.mean(f1s))
                        base = base_f1
                        rows.append({"d": d, "tau_over_sigma": tau, "model": mname, "mode": mode,
                                     "key_error_rate": q, "sep_used": round(float(sep), 3),
                                     "macro_f1": round(float(np.mean(f1s)), 4),
                                     "inflation_pts": round((float(np.mean(f1s)) - base) * 100, 2),
                                     "leaking_plants": int(np.mean(gt_n)) if gt_n else "",
                                     "dedup_exact_recall_pct": round(float(np.mean(ex)), 1) if ex else "",
                                     "dedup_tolerance_recall_pct": round(float(np.mean(tol)), 1) if tol else "",
                                     "eps_label_free": round(float(np.mean(eps_l)), 4) if eps_l else ""})
                        print(f"d={d:3d} tau={tau:3.1f} {mname:13s} {mode:8s} q={q:.2f} "
                              f"infl={rows[-1]['inflation_pts']:+6.2f} "
                              f"exact={rows[-1]['dedup_exact_recall_pct']} "
                              f"tol={rows[-1]['dedup_tolerance_recall_pct']}")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "SIM_detectability.csv", index=False)
    pd.set_option("display.width", 240)
    print("\n=== inflation_pts at q=0.25, by route ===")
    print(t[t.key_error_rate == 0.25].pivot_table(index=["d", "tau_over_sigma"], columns=["model", "mode"],
                                                  values="inflation_pts").round(2).to_string())
    print("\n=== detectability of the same 25% fragmentation (RF_highcap rows) ===")
    s = t[(t.model == "RF_highcap") & (t.key_error_rate == 0.25)]
    print(s[["d", "tau_over_sigma", "mode", "leaking_plants", "dedup_exact_recall_pct",
             "dedup_tolerance_recall_pct", "inflation_pts"]].to_string(index=False))
    for mode in ("distinct", "copy"):
        w = s[s["mode"] == mode]
        if len(w):
            print(f"{mode}: exact-dedup recall {w.dedup_exact_recall_pct.mean():.1f}%  "
                  f"tolerance-dedup recall {w.dedup_tolerance_recall_pct.mean():.1f}%  "
                  f"inflation {w.inflation_pts.mean():+.2f} pts")
    print(f"\nDONE -> {OUT / 'SIM_detectability.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
