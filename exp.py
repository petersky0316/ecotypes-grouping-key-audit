"""Protocol-inflation experiments on the Sarić et al. (2025) ecotype feature tables.

Uses only shipped data. Every experiment is keyed on a physical plant identity
(camera|rig|pot) recovered from the shipped filenames.

Outputs CSVs to out/ and prints a summary per section.
"""

import copy
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit import TABLES, load  # noqa: E402  (reuses the validated filename parser)

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
SEEDS = (0, 1, 2)
NJOBS = int(__import__("os").environ.get("PHENO_NJOBS", "8"))

FEATS = ["Color distribution modes", "Rank #unique colors", "Spectral distribution modes",
         "SIFT", "Pixel entropy", "HoG", "LoG", "VGG16", "ResNet50"]

MODELS = {
    "RF": lambda s: RandomForestClassifier(n_estimators=300, n_jobs=NJOBS,
                                          max_features="sqrt", random_state=s),
    "LR": lambda s: make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=3000, random_state=s)),
    "HGB": lambda s: HistGradientBoostingClassifier(random_state=s),
}


def metrics(y_true, y_pred):
    return {"macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "balanced_acc": balanced_accuracy_score(y_true, y_pred),
            "acc": float((y_true == y_pred).mean())}


def build(key):
    df = load(key)
    df = df[df["parsed"]].reset_index(drop=True)
    return df


def plant_partition(plants, classes, frac_test, seed):
    """Split *distinct* plants into train/test, stratified on the plant's class label."""
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for cls in np.unique(classes):
        p = np.unique(plants[classes == cls])
        rng.shuffle(p)
        n_te = max(1, int(round(frac_test * len(p))))
        te.extend(p[:n_te])
        tr.extend(p[n_te:])
    return set(tr), set(te)


def exp_ladder(df, tag, rows):
    """Inject duplicated plants across the decision boundary at rate f."""
    X, y = df[FEATS].to_numpy(), df["class"].to_numpy()
    plant = df["plant_id"].to_numpy()
    for seed in SEEDS:
        tr_plants, te_plants = plant_partition(plant, y, 0.2, seed)
        in_tr = np.isin(plant, list(tr_plants))
        in_te = np.isin(plant, list(te_plants))
        te_sorted = np.array(sorted(te_plants))
        # plants that legitimately sit on both sides because their replicate key
        # was re-used across datasets (only for the drifted protocol)
        for mname in ("RF", "LR"):
            for f in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
                rng = np.random.default_rng(1000 + seed)
                k = int(round(f * len(te_sorted)))
                injected = set(rng.choice(te_sorted, size=k, replace=False)) if k else set()
                extra = in_tr | np.isin(plant, list(injected))
                mdl = MODELS[mname](seed)
                mdl.fit(X[extra], y[extra])
                m = metrics(y[in_te], mdl.predict(X[in_te]))
                rows.append({"exp": "leakage_ladder", "table": tag, "model": mname,
                             "seed": seed, "leak_frac": f, "n_leaked_plants": k,
                             "n_train_rows": int(extra.sum()), **m})
    return rows


def exp_protocols(df, tag, rows):
    """Cross-validated accuracy under four defensible grouping conventions."""
    X, y = df[FEATS].to_numpy(), df["class"].to_numpy()
    keycols = {
        "image": np.arange(len(df)),                              # naive: one group per image
        "plant": df["plant_id"].to_numpy(),                       # physical plant
        "rep_within": (df["dataset"] + "|" + df["class"] + "|" + df["replicate"]).to_numpy(),
        "rep_pooled": (df["class"] + "|" + df["replicate"]).to_numpy(),
    }
    for kname, groups in keycols.items():
        groups = np.asarray(groups).astype(str)
        ngrp = len(np.unique(groups))
        for mname, mk in MODELS.items():
            f1s, bas, accs = [], [], []
            for seed in SEEDS[:1] if mname == "HGB" else SEEDS:
                splits = (list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
                          if kname == "image"
                          else list(GroupKFold(5).split(X, y, groups)))
                for tr, te in splits:
                    mdl = mk(seed)
                    mdl.fit(X[tr], y[tr])
                    m = metrics(y[te], mdl.predict(X[te]))
                    f1s.append(m["macro_f1"]); bas.append(m["balanced_acc"]); accs.append(m["acc"])
            rows.append({"exp": "protocol", "table": tag, "grouping": kname, "n_groups": ngrp,
                         "model": mname, "macro_f1": round(np.mean(f1s), 4),
                         "sd_f1": round(np.std(f1s), 4),
                         "balanced_acc": round(np.mean(bas), 4), "acc": round(np.mean(accs), 4)})
    return rows


def exp_ci(df, tag, rows):
    """Naive iid bootstrap vs plant-clustered bootstrap: pseudo-replication effect."""
    X, y = df[FEATS].to_numpy(), df["class"].to_numpy()
    plant = df["plant_id"].to_numpy()
    tr_plants, te_plants = plant_partition(plant, y, 0.2, 0)
    in_tr = np.isin(plant, list(tr_plants))
    in_te = np.isin(plant, list(te_plants))
    mdl = MODELS["RF"](0).fit(X[in_tr], y[in_tr])
    te_idx = np.where(in_te)[0]
    pred = mdl.predict(X[te_idx])
    truth, yhat, pl = y[te_idx], pred, plant[te_idx]

    rng = np.random.default_rng(7)
    labels = np.unique(truth)
    plants_by_class = {c: np.unique(pl[truth == c]) for c in labels}
    naive, clust = [], []
    for _ in range(400):
        i = rng.integers(0, len(truth), len(truth))
        naive.append(f1_score(truth[i], yhat[i], labels=labels, average="macro", zero_division=0))
        ups = np.concatenate([rng.choice(us, size=len(us), replace=True)
                              for us in plants_by_class.values()])
        sel = np.concatenate([np.where(pl == u)[0] for u in ups])
        clust.append(f1_score(truth[sel], yhat[sel], labels=labels, average="macro", zero_division=0))
    naive, clust = np.array(naive), np.array(clust)
    for nm, arr in (("iid_image_bootstrap", naive), ("plant_cluster_bootstrap", clust)):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        rows.append({"exp": "confidence_intervals", "table": tag, "scheme": nm,
                     "n_units": len(np.unique(pl)) if "cluster" in nm else len(truth),
                     "point": round(float(f1_score(truth, yhat, average="macro", zero_division=0)), 4),
                     "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
                     "ci_width": round(float(hi - lo), 4),
                     "sd": round(float(arr.std()), 4)})
    return rows


def exp_transfer(df, tag, rows):
    """Batch shift, with and without removing plants whose identity is shared
    between the two shipped sub-datasets (the re-labelled plants from the audit)."""
    X, y = df[FEATS].to_numpy(), df["class"].to_numpy()
    ds = df["dataset"].to_numpy()
    plant = df["plant_id"].to_numpy()
    a, b = "accessions_dataset1", "accessions_dataset2"
    pa = set(plant[ds == a])
    pb = set(plant[ds == b])
    shared = pa & pb
    for src, dst in ((a, b), (b, a)):
        for drop_shared in (False, True):
            keep = np.ones(len(df), bool) if not drop_shared else ~np.isin(plant, list(shared))
            tr = (ds == src) & keep
            te = (ds == dst) & keep
            common = np.intersect1d(y[tr], y[te])
            if tr.sum() < 50 or te.sum() < 50 or len(common) < 2:
                continue
            tr = tr & np.isin(y, common)
            te = te & np.isin(y, common)
            for mname in ("RF", "LR"):
                mdl = MODELS[mname](0).fit(X[tr], y[tr])
                m = metrics(y[te], mdl.predict(X[te]))
                rows.append({"exp": "cross_batch_transfer", "table": tag, "model": mname,
                             "train_set": src.replace("accessions_", ""),
                             "test_set": dst.replace("accessions_", ""),
                             "drifted_plants_removed": drop_shared,
                             "n_train": int(tr.sum()), "n_test": int(te.sum()),
                             "n_train_plants": int(pd.unique(plant[tr]).size),
                             "n_test_plants": int(pd.unique(plant[te]).size),
                             "shared_classes": int(len(common)), **m})
    return rows


def exp_effective_n(df, tag, rows):
    """How much information a single image carries about its plant."""
    X, y = df[FEATS].to_numpy(), df["class"].to_numpy()
    plant = df["plant_id"].to_numpy()
    per = pd.DataFrame({"plant": plant, "class": y}).groupby("plant")["class"].nunique()
    sizes = pd.Series(plant).value_counts()
    rows.append({"exp": "effective_n", "table": tag, "images": len(df), "plants": len(sizes),
                 "images_per_plant_mean": round(float(sizes.mean()), 2),
                 "images_per_plant_max": int(sizes.max()),
                 "plants_with_single_class": int((per == 1).sum()),
                 "design_effect": round(float(len(df) / len(sizes)), 2)})
    return rows


def show(sub, e, cols):
    s = sub[sub["exp"] == e]
    if not len(s):
        return
    keep = [c for c in cols if c in s.columns]
    print(f"\n--- {e} ---")
    print(s[keep].dropna(axis=1, how="all").to_string(index=False))


def main():
    rows = []
    for key in TABLES:
        df = build(key)
        print(f"\n### table={key} rows={len(df)} plants={df['plant_id'].nunique()} "
              f"classes={df['class'].nunique()}")
        exp_protocols(df, key, rows)
        exp_ladder(df, key, rows)
        exp_ci(df, key, rows)
        exp_transfer(df, key, rows)
        exp_effective_n(df, key, rows)
        t = pd.DataFrame(rows)
        t.to_csv(OUT / "EXP_results_partial.csv", index=False)
        sub = t[t["table"] == key]
        show(sub, "protocol", ["grouping", "n_groups", "model", "macro_f1", "sd_f1",
                               "balanced_acc", "acc"])
        show(sub, "confidence_intervals", ["scheme", "n_units", "point", "ci_lo", "ci_hi",
                                           "ci_width", "sd"])
        show(sub, "cross_batch_transfer", ["model", "train_set", "test_set",
                                           "drifted_plants_removed", "n_train", "n_test",
                                           "n_train_plants", "n_test_plants",
                                           "shared_classes", "macro_f1", "balanced_acc", "acc"])
        show(sub, "effective_n", ["images", "plants", "images_per_plant_mean",
                                  "images_per_plant_max", "design_effect"])
        lad = sub[sub["exp"] == "leakage_ladder"]
        if len(lad):
            piv = (lad.groupby(["model", "leak_frac"])["macro_f1"].mean().unstack().round(4))
            print("\n--- leakage_ladder (macro-F1, mean over 3 seeds) ---")
            print(piv.to_string())
            print("\ndelta vs f=0 (percentage points):")
            print((piv.sub(piv[0.0], axis=0) * 100).round(2).to_string())
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "EXP_results.csv", index=False)
    for e, g in t.groupby("exp"):
        g.to_csv(OUT / f"EXP_{e}.csv", index=False)
    print("\nDONE ->", OUT / "EXP_results.csv")


if __name__ == "__main__":
    sys.exit(main())
