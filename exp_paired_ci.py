"""Paired protocol comparison on a shared evaluation set.

The image-level and plant-level numbers in exp.py come from different test partitions, so their
difference has no interval. Here the two protocols are evaluated on *the same rows*, none of which
either model was trained on:

  S        = frames of the 20% of plants held out by the plant-level protocol
  F_test   = a random 20% of all frames, held out by the frame-level protocol
  E = S ^ F_test  -> the shared evaluation rows
  model A  excludes every filename in F_test, including cross-library copies;
           other frames of the plants in E may remain.
  model B  excludes all frames of plants in S.

The training pools differ in both identity exposure and row count. Delta on E is a paired
protocol contrast, not a training-size-controlled causal effect. Its CI uses a class-stratified
plant bootstrap; plantwise signs are descriptive because macro-F1 is not additive over plants.

Outputs: out/EXP_paired_ci.csv
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exp import FEATS, build  # noqa: E402

OUT = HERE / "out"
N_SEEDS = 5
N_BOOT = 2000
NJOBS = int(os.environ.get("PHENO_NJOBS", "6"))
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

MODELS = {
    "RF": lambda s: RandomForestClassifier(n_estimators=300, n_jobs=NJOBS,
                                           max_features="sqrt", random_state=s),
    "LR": lambda s: make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=3000, random_state=s)),
    "HGB": lambda s: HistGradientBoostingClassifier(random_state=s),
}


def macro_f1_subset(y, p, labels):
    """macro-F1 on a fixed label set, so a bootstrap resample cannot change what is averaged."""
    tot = 0.0
    for c in labels:
        yc, pc = y == c, p == c
        tp = np.count_nonzero(yc & pc)
        fp = np.count_nonzero(~yc & pc)
        fn = np.count_nonzero(yc & ~pc)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        tot += 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return tot / len(labels)


def paired_run(df, mname, seed):
    X, y = df[FEATS].to_numpy(float), df["class"].to_numpy()
    plant = df["plant_id"].to_numpy()
    plants = np.unique(plant)
    rng = np.random.default_rng(seed)
    te_plants = rng.choice(plants, size=max(2, len(plants) // 5), replace=False)
    in_S = np.isin(plant, te_plants)
    rows_S = np.flatnonzero(in_S)
    f_test = np.zeros(len(df), bool)
    f_test[rng.permutation(len(df))[:len(df) // 5]] = True
    E = np.intersect1d(rows_S, np.flatnonzero(f_test))
    if len(E) < 50:
        return None
    labels = np.unique(y[E])
    filenames = df["filename"].to_numpy()
    train_A = ~np.isin(filenames, filenames[f_test])
    train_B = ~in_S
    assert not set(filenames[E]) & set(filenames[train_A])
    assert not set(filenames[E]) & set(filenames[train_B])
    mA = MODELS[mname](seed).fit(X[train_A], y[train_A])
    mB = MODELS[mname](seed).fit(X[train_B], y[train_B])
    pa, pb = mA.predict(X[E]), mB.predict(X[E])
    delta = macro_f1_subset(y[E], pa, labels) - macro_f1_subset(y[E], pb, labels)

    ye = y[E]
    e_plants = np.unique(plant[E])
    byp = {u: np.flatnonzero(plant[E] == u) for u in e_plants}
    codes = {u: i for i, u in enumerate(e_plants)}
    lab_of = np.array([pd.Series(ye[byp[u]]).mode().iloc[0] for u in e_plants])
    by_class = {}
    for i, u in enumerate(e_plants):
        by_class.setdefault(lab_of[i], []).append(i)
    boots = []
    for _ in range(N_BOOT):
        # cluster resample stratified by class: a singleton class must not vanish from a draw,
        # or the macro average loses that term and the interval misses the point estimate
        pick = np.concatenate([rng.choice(np.array(us), size=len(us), replace=True)
                               for us in by_class.values()])
        idx = np.concatenate([byp[e_plants[i]] for i in pick])
        boots.append(macro_f1_subset(ye[idx], pa[idx], labels)
                     - macro_f1_subset(ye[idx], pb[idx], labels))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    signs = np.sign([macro_f1_subset(ye[byp[u]], pa[byp[u]], labels)
                     - macro_f1_subset(ye[byp[u]], pb[byp[u]], labels) for u in e_plants])
    pos = int((signs > 0).sum())
    n_neg = int((signs < 0).sum())
    return {"n_eval_rows": int(len(E)), "n_eval_plants": int(len(signs)),
            "n_eval_classes": int(len(labels)),
            "classes_single_plant": int(sum(1 for us in by_class.values() if len(us) == 1)),
            "n_train_frame_proto": int(train_A.sum()),
            "n_train_plant_proto": int(train_B.sum()),
            "n_copy_rows_excluded": int(((~f_test) & (~train_A)).sum()),
            "n_eval_filename_overlap_frame": 0,
            "n_eval_filename_overlap_plant": 0,
            "n_train_plants_frame_proto": int(pd.unique(plant[train_A]).size),
            "n_train_plants_plant_proto": int(pd.unique(plant[train_B]).size),
            "macro_f1_frame": round(macro_f1_subset(y[E], pa, labels), 4),
            "macro_f1_plant": round(macro_f1_subset(y[E], pb, labels), 4),
            "delta_pts": round(delta * 100, 2),
            "ci_lo_pts": round(lo * 100, 2), "ci_hi_pts": round(hi * 100, 2),
            "boot_excl_zero_pct": round(100.0 * np.mean(np.array(boots) > 0), 1),
            "sign_positive_plants": pos, "sign_negative_plants": n_neg}


def main():
    rows = []
    for key in ("raw", "cropped"):
        df = build(key)
        for mname in MODELS:
            for seed in range(N_SEEDS):
                r = paired_run(df, mname, seed)
                if r is None:
                    print(f"  {key}/{mname}/seed{seed}: skipped (evaluation set too small)")
                    continue
                rows.append({"table": key, "model": mname, "seed": seed, **r})
                print(f"  {key}/{mname}/seed{seed}: frame={r['macro_f1_frame']:.4f} "
                      f"plant={r['macro_f1_plant']:.4f} delta={r['delta_pts']:+.2f} pts "
                      f"CI[{r['ci_lo_pts']:+.2f},{r['ci_hi_pts']:+.2f}] "
                      f"descriptive positive signs {r['sign_positive_plants']}/{r['n_eval_plants']}")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "EXP_paired_ci.csv", index=False)
    pd.set_option("display.width", 240)
    print("\n=== mean over seeds ===")
    print(t.groupby(["table", "model"])[["macro_f1_frame", "macro_f1_plant", "delta_pts",
                                         "ci_lo_pts", "ci_hi_pts", "boot_excl_zero_pct"]].mean().round(4).to_string())
    print("\ncells whose bootstrap CI excludes 0: "
          f"{int((t.ci_lo_pts > 0).sum())}/{len(t)}")
    print(f"\nDONE -> {OUT / 'EXP_paired_ci.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
