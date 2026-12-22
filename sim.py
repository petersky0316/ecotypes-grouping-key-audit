"""Calibrated simulation: how accuracy inflation scales with leakage fraction,
feature dimensionality and model capacity.

The generating process mirrors the structure measured in the shipped tables:
per-plant latent appearance + class centroid + frame noise + a shared temporal trend.
Leakage = cloning a fraction f of held-out plants' full trajectories into train.

Purpose: the shipped tables only expose 9 summary scalars, so the *measured* inflation
is a lower-capacity probe. This simulator is calibrated to that probe at d=9 and then
extrapolated to representation sizes typical of CNN embeddings.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

N_PLANTS = 422          # cropped table: distinct camera|rig|pot
N_FRAMES = (8, 26)      # measured per-plant date span
LEAK = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def make_data(d, n_cls, tau, sigma, sep, seed, n_plants=N_PLANTS):
    rng = np.random.default_rng(seed)
    centroids = rng.normal(0, sep, size=(n_cls, d))
    X, y, pid, t = [], [], [], []
    for i in range(n_plants):
        c = int(rng.integers(0, n_cls))
        u = rng.normal(0, tau, size=d)                 # stable per-plant appearance
        n = int(rng.integers(*N_FRAMES))
        trend = rng.normal(0, 1, size=d) * 0.05 * sep  # shared growth direction
        for k in range(n):
            X.append(centroids[c] + u + trend * k + rng.normal(0, sigma, size=d))
            y.append(c)
            pid.append(i)
            t.append(k)
    return np.array(X), np.array(y), np.array(pid), np.array(t)


def split_by_plant(pid, y, frac_test, seed):
    rng = np.random.default_rng(seed)
    plants = np.unique(pid)
    te = rng.choice(plants, size=int(round(frac_test * len(plants))), replace=False)
    in_te = np.isin(pid, te)
    return ~in_te, in_te, te


def run(model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr)
    return f1_score(yte, model.predict(Xte), average="macro", zero_division=0)


def main():
    rows = []
    models = {
        "LR_lowcap": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1)),
        "RF_highcap": lambda s: RandomForestClassifier(n_estimators=150, n_jobs=4, random_state=s),
        "KNN_memorize": lambda s: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1)),
    }
    grid = [(9, 25), (64, 25), (256, 25)]        # (d, n_cls) — n_cls fixed at the real 25
    tau_sigma = (0.3, 1.0, 2.0)                     # plant variability / frame noise
    for d, n_cls in grid:
        for tau in tau_sigma:
            for mname, mk in models.items():
                accs = {f: [] for f in LEAK}
                for seed in (0, 1, 2):
                    X, y, pid, _ = make_data(d, n_cls, tau, 1.0, 3.0, seed)
                    tr, te, te_plants = split_by_plant(pid, y, 0.2, seed)
                    for f in LEAK:
                        rng = np.random.default_rng(100 + seed)
                        k = int(round(f * len(te_plants)))
                        inj = rng.choice(te_plants, size=k, replace=False) if k else []
                        extra = tr | (np.isin(pid, inj) & ~tr)
                        accs[f].append(run(mk(seed), X[extra], y[extra], X[te], y[te]))
                base = float(np.mean(accs[0.0]))
                for f in LEAK:
                    rows.append({"d": d, "n_classes": n_cls, "tau_over_sigma": tau,
                                 "model": mname, "leak_frac": f,
                                 "macro_f1": round(float(np.mean(accs[f])), 4),
                                 "sd": round(float(np.std(accs[f])), 4),
                                 "delta_points": round((np.mean(accs[f]) - base) * 100, 2)})
                print(f"d={d:3d} tau/s={tau:4.1f} {mname:12s} clean={base:.4f} "
                      f"delta@0.25={rows[-4]['delta_points']:+.2f} "
                      f"delta@1.0={rows[-1]['delta_points']:+.2f}")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "SIM_inflation_grid.csv", index=False)
    wide = t.pivot_table(index=["d", "tau_over_sigma", "model"], columns="leak_frac",
                         values="delta_points")
    wide.to_csv(OUT / "SIM_delta_wide.csv")
    print("\n=== delta macro-F1 (percentage points) vs clean baseline ===")
    print(wide.round(2).to_string())
    # slope of inflation per unit leaked fraction, the transferable summary number
    sl = []
    for (d, tau, m), g in t.groupby(["d", "tau_over_sigma", "model"]):
        g = g.sort_values("leak_frac")
        x, yv = g["leak_frac"].to_numpy(), g["delta_points"].to_numpy()
        sl.append({"d": d, "tau_over_sigma": tau, "model": m,
                   "points_per_full_leak": round(float(yv[-1]), 2),
                   "slope_pts_per_10pct_leak": round(float(np.polyfit(x, yv, 1)[0] / 10), 3)})
    s = pd.DataFrame(sl)
    s.to_csv(OUT / "SIM_slopes.csv", index=False)
    print("\n=== inflation slope ===")
    print(s.to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
