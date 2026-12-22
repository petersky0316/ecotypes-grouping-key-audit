"""Synthetic fragmentation and merging of grouping keys.

Fragmentation can expose specimens across group folds. Merging reduces assignable keys, not
specimen counts; predictive changes depend on the generated data and learner.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

N_PLANTS = 422
N_CLS = 25
N_FRAMES = (8, 26)
RATES = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
TARGET = 0.30
SEP_GRID = np.geomspace(0.4, 12.0, 9)

MODELS = {
    "LR_lowcap": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, C=0.5)),
    "RF_highcap": lambda s: RandomForestClassifier(n_estimators=80, n_jobs=4, random_state=s),
    "KNN_memorize": lambda s: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1)),
}


def make_data(d, tau, sep, seed):
    """Frames of each plant are split across two acquisition batches, as in the tables."""
    rng = np.random.default_rng(seed)
    centroids = rng.normal(0, sep, size=(N_CLS, d))
    X, y, plant, batch = [], [], [], []
    for i in range(N_PLANTS):
        c = int(rng.integers(0, N_CLS))
        u = rng.normal(0, tau, size=d)
        n = int(rng.integers(*N_FRAMES))
        trend = rng.normal(0, 0.05 * sep, size=d)
        b = rng.integers(0, 2, size=n)
        for k in range(n):
            X.append(centroids[c] + u + trend * k + rng.normal(0, 1.0, size=d))
            y.append(c)
            plant.append(i)
            batch.append(b[k])
    return np.array(X), np.array(y), np.array(plant), np.array(batch)


def fragment_keys(plant, batch, q, seed):
    """Give a q-fraction of plants a second key for their batch-1 frames."""
    rng = np.random.default_rng(seed)
    plants = np.unique(plant)
    hit = set(rng.choice(plants, size=int(round(q * len(plants))), replace=False))
    keys = plant.astype(object).copy()
    for i, p in enumerate(plant):
        if p in hit and batch[i] == 1:
            keys[i] = f"{p}#drift"
    return keys


def merge_keys(plant, q, seed):
    """Collapse a q-fraction of plants pairwise onto a shared key."""
    rng = np.random.default_rng(seed)
    plants = np.unique(plant)
    perm = rng.permutation(plants)
    n_pair = int(round(q * len(plants) / 2))
    remap = {}
    for j in range(n_pair):
        a, b = perm[2 * j], perm[2 * j + 1]
        remap[int(b)] = f"merged-{int(a)}"
        remap.setdefault(int(a), f"merged-{int(a)}")
    return np.array([remap.get(int(p), int(p)) for p in plant], dtype=object)


def score(X, y, keys, mk, seed):
    f1s = []
    for tr, te in GroupKFold(5).split(X, y, keys):
        m = mk(seed)
        m.fit(X[tr], y[tr])
        f1s.append(f1_score(y[te], m.predict(X[te]), average="macro", zero_division=0))
    return float(np.mean(f1s))


def calibrate(mk, d, tau, target):
    best, gap = None, 9e9
    for sep in SEP_GRID:
        X, y, plant, batch = make_data(d, tau, sep, 0)
        c = score(X, y, plant.astype(str), mk, 0)
        if abs(c - target) < gap:
            best, gap = sep, abs(c - target)
        if c > target:
            break
    return best, gap


def main():
    rows = []
    for d in (9, 64, 256):
        for tau in (1.0, 2.0):
            for mname, mk in MODELS.items():
                sep, gap = calibrate(mk, d, tau, TARGET)
                if sep is None or gap > 0.12:
                    print(f"skip d={d} tau={tau} {mname} (gap {gap:.3f})")
                    continue
                base = None
                for mode in ("fragment", "merge"):
                    vals = []
                    for q in RATES:
                        cs = []
                        for seed in (0, 1, 2):
                            X, y, plant, batch = make_data(d, tau, sep, seed)
                            keys = (fragment_keys(plant, batch, q, seed) if mode == "fragment"
                                    else merge_keys(plant, q, seed))
                            cs.append(score(X, y, np.asarray(keys).astype(str), mk, seed))
                        vals.append(float(np.mean(cs)))
                    if mode == "fragment":
                        base = vals[0]
                    for q, v in zip(RATES, vals):
                        rows.append({"d": d, "tau_over_sigma": tau, "model": mname,
                                     "sep_used": round(float(sep), 3), "mode": mode,
                                     "key_error_rate": q, "macro_f1": round(v, 4),
                                     "delta_vs_clean_points": round((v - base) * 100, 2),
                                     "n_keys": ""})
                    print(f"d={d:3d} tau={tau:3.1f} {mname:13s} [{mode:8s}] clean={base:.3f} "
                          + " ".join(f"{q}:{100 * (v - base):+.1f}" for q, v in zip(RATES, vals)))
    t = pd.DataFrame(rows)
    t.drop(columns=["n_keys"], inplace=True)
    t.to_csv(OUT / "SIM_keyintegrity.csv", index=False)
    print("\n=== delta vs clean (percentage points), by corruption mode ===")
    print(t.pivot_table(index=["d", "tau_over_sigma", "model"], columns=["mode", "key_error_rate"],
                        values="delta_vs_clean_points").round(2).to_string())
    frag = t[t["mode"] == "fragment"]
    print("\n=== fragmentation: points per 10% of plants given a split key ===")
    sl = []
    for (d, tau, m), g in frag.groupby(["d", "tau_over_sigma", "model"]):
        g = g.sort_values("key_error_rate")
        sl.append({"d": d, "tau_over_sigma": tau, "model": m,
                   "clean_f1": round(float(g.iloc[0]["macro_f1"]), 4),
                   "pts_at_full_fragmentation": round(float(g.iloc[-1]["delta_vs_clean_points"]), 2),
                   "slope_pts_per_10pct": round(float(np.polyfit(g["key_error_rate"],
                                                                 g["delta_vs_clean_points"], 1)[0] / 10), 3)})
    s = pd.DataFrame(sl)
    s.to_csv(OUT / "SIM_keyintegrity_slopes.csv", index=False)
    print(s.to_string(index=False))
    print("\nmerge-mode mean delta at q=1.0: %.2f pts" % float(
        t[(t["mode"] == "merge") & (t["key_error_rate"] == 1.0)]["delta_vs_clean_points"].mean()))


if __name__ == "__main__":
    sys.exit(main())
