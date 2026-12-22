"""Matched-baseline calibration of leakage inflation.

The first grid was invalid: with a fixed centroid separation, class signal grows as
sqrt(d), so d>=64 saturated at macro-F1 1.0000 and every inflation delta was masked by
the ceiling. Inflation can only be compared between settings that have the SAME
un-leaked accuracy, so here the class separation is solved for (per d, per tau, per
model) until the clean baseline lands on a target band, and only then is the leakage
ladder measured.

Generating process mirrors the shipped tables: 422 plants, 25 classes, 8-26 frames per
plant, stable per-plant appearance offset + class centroid + frame noise + trend.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

N_PLANTS = 422
N_CLS = 25
N_FRAMES = (8, 26)
LEAK = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
TARGETS = (0.15, 0.30, 0.50)
SEP_GRID = np.geomspace(0.4, 12.0, 9)

MODELS = {
    "LR_lowcap": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, C=0.5)),
    "RF_highcap": lambda s: RandomForestClassifier(n_estimators=80, n_jobs=4, random_state=s),
    "KNN_memorize": lambda s: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1)),
}


def make_data(d, tau, sigma, sep, seed):
    rng = np.random.default_rng(seed)
    centroids = rng.normal(0, sep, size=(N_CLS, d))
    X, y, pid = [], [], []
    for i in range(N_PLANTS):
        c = int(rng.integers(0, N_CLS))
        u = rng.normal(0, tau, size=d)
        n = int(rng.integers(*N_FRAMES))
        trend = rng.normal(0, 0.05 * sep, size=d)
        for k in range(n):
            X.append(centroids[c] + u + trend * k + rng.normal(0, sigma, size=d))
            y.append(c)
            pid.append(i)
    return np.array(X), np.array(y), np.array(pid)


def plant_split(pid, seed, frac_test=0.2):
    rng = np.random.default_rng(seed)
    plants = np.unique(pid)
    te = rng.choice(plants, size=int(round(frac_test * len(plants))), replace=False)
    in_te = np.isin(pid, te)
    return ~in_te, in_te, te


def eval_ladder(mk, d, tau, sep, seed):
    X, y, pid = make_data(d, tau, 1.0, sep, seed)
    tr, te, te_plants = plant_split(pid, seed)
    out = []
    for f in LEAK:
        rng = np.random.default_rng(100 + seed)
        k = int(round(f * len(te_plants)))
        inj = rng.choice(te_plants, size=k, replace=False) if k else np.array([], int)
        extra = tr | (np.isin(pid, inj) & ~tr)
        mdl = mk(seed)
        mdl.fit(X[extra], y[extra])
        out.append(f1_score(y[te], mdl.predict(X[te]), average="macro", zero_division=0))
    return np.array(out)


def eval_clean(mk, d, tau, sep, seed=0):
    X, y, pid = make_data(d, tau, 1.0, sep, seed)
    tr, te, _ = plant_split(pid, seed)
    mdl = mk(seed)
    mdl.fit(X[tr], y[tr])
    return f1_score(y[te], mdl.predict(X[te]), average="macro", zero_division=0)


def solve_sep(mk, d, tau, target):
    """Pick the class separation whose clean (f=0) macro-F1 is closest to target."""
    best, best_gap = None, 9e9
    for sep in SEP_GRID:
        clean = eval_clean(mk, d, tau, sep)
        gap = abs(clean - target)
        if gap < best_gap:
            best, best_gap = sep, gap
        if clean > target:      # monotone in sep; stop once past the target
            break
    return best, best_gap


def main():
    rows = []
    for d in (9, 64, 256):
        for tau in (0.3, 1.0, 2.0):
            for mname, mk in MODELS.items():
                for target in TARGETS:
                    sep, gap = solve_sep(mk, d, tau, target)
                    if sep is None or gap > 0.10:
                        print(f"skip d={d} tau={tau} {mname} target={target} "
                              f"(unreachable, gap={gap:.3f})")
                        continue
                    curves = np.array([eval_ladder(mk, d, tau, sep, s) for s in (0, 1, 2)])
                    mean = curves.mean(0)
                    for f, v in zip(LEAK, mean):
                        rows.append({"d": d, "tau_over_sigma": tau, "model": mname,
                                     "clean_target": target, "sep_used": round(float(sep), 3),
                                     "calib_gap": round(float(gap), 3), "leak_frac": f,
                                     "macro_f1": round(float(v), 4),
                                     "delta_points": round(float(v - mean[0]) * 100, 2),
                                     "delta_rel_pct_of_headroom": round(
                                         float((v - mean[0]) / max(1e-9, 1.0 - mean[0])) * 100, 1)})
                    print(f"d={d:3d} tau={tau:4.1f} {mname:13s} target={target:.2f} "
                          f"sep={sep:5.2f} clean={mean[0]:.3f} "
                          f"@0.25={100*(mean[2]-mean[0]):+6.2f} @1.0={100*(mean[-1]-mean[0]):+6.2f}")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "SIM_matched_grid.csv", index=False)

    print("\n=== delta macro-F1 (percentage points) at matched clean baseline ===")
    w = t.pivot_table(index=["clean_target", "d", "tau_over_sigma", "model"],
                      columns="leak_frac", values="delta_points")
    print(w.round(2).to_string())

    sl = []
    for (ct, d, tau, m), g in t.groupby(["clean_target", "d", "tau_over_sigma", "model"]):
        g = g.sort_values("leak_frac")
        x, yv = g["leak_frac"].to_numpy(), g["delta_points"].to_numpy()
        sl.append({"clean_target": ct, "d": d, "tau_over_sigma": tau, "model": m,
                   "clean_f1": round(float(g.iloc[0]["macro_f1"]), 4),
                   "pts_at_full_leak": round(float(yv[-1]), 2),
                   "slope_pts_per_10pct": round(float(np.polyfit(x, yv, 1)[0] / 10), 3)})
    s = pd.DataFrame(sl).sort_values(["clean_target", "d", "tau_over_sigma", "model"])
    s.to_csv(OUT / "SIM_matched_slopes.csv", index=False)
    print("\n=== inflation slope (matched baseline) ===")
    print(s.to_string(index=False))
    print("\nmean slope by model:")
    print(s.groupby("model")["slope_pts_per_10pct"].mean().round(3).to_string())
    print("\nmean slope by tau/sigma:")
    print(s.groupby("tau_over_sigma")["slope_pts_per_10pct"].mean().round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
