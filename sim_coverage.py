"""Empirical coverage of the two confidence-interval schemes people actually report.

A metric estimated from repeated frames of few plants is a cluster sample. Whether the naive iid
bootstrap is anti-conservative is not a matter of CI width -- it is a coverage question.

Design (a coverage study needs a fixed estimand):
  * one population of plants, split once into a training partition and a large evaluation partition
  * the estimand is macro-F1 of the trained model over ALL evaluation frames, on a FIXED label set
  * a replicate draws k plants *per class* (so the class composition matches the estimand and the
    only difference between schemes is the resampling unit), builds a 95% interval inside that
    replicate either by resampling frames (iid) or plants (cluster), and records whether the
    interval contains the estimand

Drawing an unstratified plant subsample would change which classes are present, and macro-F1 on a
fixed label set scores the absent classes as zero -- that mechanical deflation, not pseudo-
replication, then dominates the coverage. Stratifying by class removes it; the label set is fixed
to all 25 classes and the evaluation pool is ~10x larger than the largest replicate.

Outputs: out/SIM_coverage.csv
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sim_keys import MODELS, N_CLS, N_FRAMES, SEP_GRID  # noqa: E402

OUT = HERE / "out"
D, TAU = 9, 1.0
N_POP = 3000
N_REP = 150
N_BOOT = 80
K_PER_CLASS = (1, 2, 5, 10, 20)
LABELS = np.arange(N_CLS)
CALIB_TARGET = 0.30


def make_pool(d, tau, sep, seed, n_plants=N_POP):
    """Frames of many plants, one class centroid per plant, frames split across two batches."""
    rng = np.random.default_rng(seed)
    centroids = rng.normal(0, sep, size=(N_CLS, d))
    X, y, plant, batch = [], [], [], []
    for i in range(n_plants):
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


def macro_f1(y, p):
    """macro-F1 on the fixed label set, ~50x cheaper than sklearn inside a bootstrap loop."""
    eq = y == p
    tp = np.bincount(np.where(eq, y, -1)[np.flatnonzero(eq)], minlength=N_CLS)
    pred_n = np.bincount(p, minlength=N_CLS)
    true_n = np.bincount(y, minlength=N_CLS)
    prec = np.divide(tp, pred_n, out=np.zeros(N_CLS), where=pred_n > 0)
    rec = np.divide(tp, true_n, out=np.zeros(N_CLS), where=true_n > 0)
    den = prec + rec
    return float(np.where(den > 0, 2 * prec * rec / np.where(den > 0, den, 1), 0.0).mean())


def calibrate_pool(mk, d, tau, target):
    """sep that puts the plant-grouped (clean) score near target -- same rule as sim_keys."""
    best, gap = None, 9e9
    for sep in SEP_GRID:
        X, y, plant, _ = make_pool(d, tau, sep, 7, n_plants=400)
        f1s = []
        for tr, te in GroupKFold(5).split(X, y, plant.astype(str)):
            m = mk(0)
            m.fit(X[tr], y[tr])
            f1s.append(macro_f1(y[te], m.predict(X[te])))
        c = float(np.mean(f1s))
        if abs(c - target) < gap:
            best, gap = sep, abs(c - target)
        if c > target:
            break
    return best, gap


def one_cell(mname, mk, sep, seed):
    X, y, plant, _ = make_pool(D, TAU, sep, seed)
    plants = np.unique(plant)
    rng = np.random.default_rng(seed)
    te_plants = set(rng.choice(plants, size=len(plants) * 4 // 10, replace=False).tolist())
    in_tr = ~np.isin(plant, list(te_plants))
    m = mk(seed)
    m.fit(X[in_tr], y[in_tr])
    te = np.flatnonzero(~in_tr)
    pred = m.predict(X[te])
    y_te, p_te, pl_te = y[te], pred, plant[te]
    estimand = macro_f1(y_te, p_te)
    by_plant = {int(u): np.flatnonzero(pl_te == u) for u in np.unique(pl_te)}
    cls_plants = {int(c): np.unique(pl_te[y_te == c]) for c in LABELS}
    cls_plants = {c: p for c, p in cls_plants.items() if len(p)}
    out = []
    for k in K_PER_CLASS:
        cov = {"iid": [], "cluster": []}
        wid = {"iid": [], "cluster": []}
        bias = {"iid": [], "cluster": []}
        for r in range(N_REP):
            rr = np.random.default_rng(10_000 * seed + r)
            # k plants per class, so every class is represented and the estimand is comparable
            sample = np.concatenate([rr.choice(p, size=min(k, len(p)), replace=False)
                                     for p in cls_plants.values()])
            rows = np.concatenate([by_plant[int(u)] for u in sample])
            sampled_by_class = {c: np.intersect1d(p, sample) for c, p in cls_plants.items()}
            for scheme in ("iid", "cluster"):
                stats = []
                for _ in range(N_BOOT):
                    if scheme == "cluster":
                        pick = np.concatenate([rr.choice(us, size=len(us), replace=True)
                                               for us in sampled_by_class.values()])
                        assert np.isin(pick, sample).all()
                        b = np.concatenate([by_plant[int(u)] for u in pick])
                    else:
                        b = rows[rr.integers(0, len(rows), len(rows))]
                    if len(np.unique(y_te[b])) < 2:
                        continue
                    stats.append(macro_f1(y_te[b], p_te[b]))
                if len(stats) < N_BOOT // 2:
                    continue
                stats = np.array(stats)
                lo, hi = np.percentile(stats, [2.5, 97.5])
                cov[scheme].append(lo <= estimand <= hi)
                wid[scheme].append(hi - lo)
                bias[scheme].append(stats.mean() - estimand)
        for scheme in ("iid", "cluster"):
            if not cov[scheme]:
                continue
            out.append({"k_plants": k * len(cls_plants), "k_per_class": k, "scheme": scheme,
                        "model": mname,
                        "coverage_pct": round(float(np.mean(cov[scheme])) * 100, 1),
                        "mean_ci_width": round(float(np.mean(wid[scheme])), 4),
                        "mean_bias": round(float(np.mean(bias[scheme])), 4)})
    return estimand, len(cls_plants), out


def main():
    rows = []
    models = tuple(os.environ.get("PHENO_COV_MODELS", "LR_lowcap,RF_highcap").split(","))
    out_csv = OUT / os.environ.get("PHENO_COV_OUT", "SIM_coverage.csv")
    for mname in models:
        mk = MODELS[mname]
        t0 = time.time()
        sep, gap = calibrate_pool(mk, D, TAU, CALIB_TARGET)
        if sep is None:
            print(f"{mname}: calibration failed (gap {gap:.3f})")
            continue
        estimand, n_cls, res = one_cell(mname, mk, sep, 0)
        for r in res:
            r.update({"model": mname, "d": D, "tau_over_sigma": TAU,
                      "sep_used": round(float(sep), 3), "estimand": round(estimand, 4),
                      "calib_gap": round(float(gap), 3), "n_classes_sampled": n_cls})
            rows.append(r)
        print(f"{mname:13s} sep={sep:.2f} estimand={estimand:.4f} classes={n_cls} "
              f"[{time.time() - t0:.0f}s]")
        for r in res:
            print(f"    k={r['k_plants']:4d} plants ({r['k_per_class']}/class) {r['scheme']:8s} "
                  f"coverage={r['coverage_pct']:5.1f}% "
                  f"width={r['mean_ci_width']:.4f} bias={r['mean_bias']:+.4f}")
    t = pd.DataFrame(rows)
    t.to_csv(out_csv, index=False)
    pd.set_option("display.width", 220)
    print("\n=== empirical coverage of a nominal 95% interval ===")
    print(t.pivot_table(index="k_plants", columns="scheme", values="coverage_pct").round(1).to_string())
    print("\n=== mean CI width ===")
    print(t.pivot_table(index="k_plants", columns=["model", "scheme"],
                        values="mean_ci_width").round(4).to_string())
    print(f"\nDONE -> {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
