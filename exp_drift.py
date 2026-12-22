"""Cross-library removal controls, including exact class-specific plant-count matching.

Outputs: out/EXP_drift_control.csv and out/EXP_drift_class_size_control.csv.
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exp import FEATS, build  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, f1_score  # noqa: E402

OUT = HERE / "out"
# An empirical p from N draws cannot go below 1/(N+1); Holm multiplies that by the family size,
# so the repeat count is what decides whether the test is *resolvable*, independently of the effect.
N_REPEATS = int(os.environ.get("PHENO_N_REPEATS", "200"))
NJOBS = int(os.environ.get("PHENO_NJOBS", "6"))
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

MODELS = {
    "RF": lambda s: RandomForestClassifier(n_estimators=200, n_jobs=NJOBS,
                                           max_features="sqrt", random_state=s),
    "LR": lambda s: make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=3000, random_state=s)),
}


def evaluate(df, keep_train_plants, keep_test_plants, mname, seed, force_classes=None):
    ds = df["dataset"].to_numpy()
    plant = df["plant_id"].to_numpy()
    y = df["class"].to_numpy()
    X = df[FEATS].to_numpy(float)
    a, b = "accessions_dataset1", "accessions_dataset2"
    tr = (ds == b) & np.isin(plant, list(keep_train_plants))
    te = (ds == a) & np.isin(plant, list(keep_test_plants))
    common = np.intersect1d(y[tr], y[te])
    if force_classes is not None:
        common = np.intersect1d(common, np.array(sorted(force_classes)))
    if tr.sum() < 50 or te.sum() < 50 or len(common) < 2:
        return None
    tr &= np.isin(y, common)
    te &= np.isin(y, common)
    m = MODELS[mname](seed)
    m.fit(X[tr], y[tr])
    pred = m.predict(X[te])
    return {"macro_f1": f1_score(y[te], pred, average="macro", zero_division=0),
            "balanced_acc": balanced_accuracy_score(y[te], pred),
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "n_train_plants": int(pd.unique(plant[tr]).size),
            "n_test_plants": int(pd.unique(plant[te]).size),
            "n_classes": int(len(common)), "classes_seen": set(common.tolist())}


def run_class_size_controls():
    df = build("cropped")
    assert df.groupby("plant_id")["class"].nunique().eq(1).all()
    a, b = "accessions_dataset1", "accessions_dataset2"
    pa = set(df.loc[df.dataset == a, "plant_id"])
    pb = set(df.loc[df.dataset == b, "plant_id"])
    shared = pa & pb
    clean = df[~df.plant_id.isin(shared)]
    classes = set(clean.loc[clean.dataset == a, "class"]) & set(clean.loc[clean.dataset == b, "class"])
    pools = {(ds, c): np.array(sorted(set(df.loc[(df.dataset == ds) & (df["class"] == c), "plant_id"])))
             for ds in (a, b) for c in sorted(classes)}
    keep_counts = {key: int(sum(u not in shared for u in us)) for key, us in pools.items()}
    assert all(n > 0 for n in keep_counts.values())
    rows = []
    for mname in MODELS:
        base = evaluate(df, pb, pa, mname, 0, classes)
        drop = evaluate(df, pb - shared, pa - shared, mname, 0, classes)
        assert base is not None and drop is not None
        for condition, result in [("all_plants", base), ("drop_shared_identity", drop)]:
            rows.append({"table": "cropped", "model": mname, "scenario": "class_and_size_matched",
                         "condition": condition, "repeat": 0, **result})
        for repeat in range(N_REPEATS):
            rng = np.random.default_rng(repeat)
            kept = {ds: set(np.concatenate([rng.choice(pools[(ds, c)], size=keep_counts[(ds, c)],
                                                       replace=False) for c in sorted(classes)]))
                    for ds in (a, b)}
            result = evaluate(df, kept[b], kept[a], mname, repeat, classes)
            assert result is not None
            assert result["n_train_plants"] == drop["n_train_plants"]
            assert result["n_test_plants"] == drop["n_test_plants"]
            assert result["n_classes"] == len(classes)
            rows.append({"table": "cropped", "model": mname, "scenario": "class_and_size_matched",
                         "condition": "drop_random_class_size_matched", "repeat": repeat, **result})
        values = np.array([r["macro_f1"] for r in rows if r["model"] == mname
                           and r["condition"] == "drop_random_class_size_matched"])
        n_tail = int((values <= drop["macro_f1"]).sum())
        print(f"class-size {mname}: all={base['macro_f1']:.4f} identity={drop['macro_f1']:.4f} "
              f"random median={np.median(values):.4f} central95={np.percentile(values,[2.5,97.5])} "
              f"tail={n_tail}/{len(values)} p={(n_tail+1)/(len(values)+1):.5f}; "
              f"all controls have {drop['n_train_plants']} train plants, "
              f"{drop['n_test_plants']} test plants and {len(classes)} classes")
    result = pd.DataFrame(rows)
    result["n_repeats"] = N_REPEATS
    result["classes_seen"] = result["classes_seen"].apply(lambda c: "|".join(sorted(c)))
    result.to_csv(OUT / "EXP_drift_class_size_control.csv", index=False)
    print("DONE ->", OUT / "EXP_drift_class_size_control.csv")
    return result


def main():
    rows = []
    for key in ("raw", "cropped"):
        df = build(key)
        ds = df["dataset"].to_numpy()
        plant = df["plant_id"].to_numpy()
        a, b = "accessions_dataset1", "accessions_dataset2"
        pa, pb = set(plant[ds == a]), set(plant[ds == b])
        shared = pa & pb
        print(f"\n### {key}: ds1 plants={len(pa)} ds2 plants={len(pb)} shared={len(shared)} "
              f"({100 * len(shared) / len(pa | pb):.1f}% of the union)")
        for mname in MODELS:
            probe = evaluate(df, pb - shared, pa - shared, mname, 0)
            scenarios = [("as_published", None)]
            if probe:
                scenarios.append(("class_matched_to_identity_drop", set(probe["classes_seen"])))
            for tag, force in scenarios:
                base = evaluate(df, pb, pa, mname, 0, force)
                if base is None:
                    print(f"  {mname}/{tag}: skipped (too few rows)")
                    continue
                rows.append({"table": key, "model": mname, "scenario": tag,
                             "condition": "all_plants", "repeat": 0, **base})
                print(f"  {mname} [{tag}] all_plants macro_f1={base['macro_f1']:.4f} "
                      f"train={base['n_train']}/{base['n_train_plants']}p "
                      f"test={base['n_test']}/{base['n_test_plants']}p "
                      f"classes={base['n_classes']}")

                r = evaluate(df, pb - shared, pa - shared, mname, 0, force)
                if r:
                    rows.append({"table": key, "model": mname, "scenario": tag,
                                 "condition": "drop_shared_identity", "repeat": 0, **r})
                    print(f"  {mname} [{tag}] drop_shared macro_f1={r['macro_f1']:.4f} "
                          f"train={r['n_train']}/{r['n_train_plants']}p "
                          f"test={r['n_test']}/{r['n_test_plants']}p "
                          f"classes={r['n_classes']}")

                n_b = len(pb) - len(pb - shared)
                n_a = len(pa) - len(pa - shared)
                if (n_b == 0 and n_a == 0) or r is None:
                    print(f"  {mname}: no identity overlap -> random control undefined")
                    continue
                vals = []
                for rep in range(N_REPEATS):
                    rng = np.random.default_rng(rep)
                    rm_b = set(rng.choice(sorted(pb), size=n_b, replace=False))
                    rm_a = set(rng.choice(sorted(pa), size=n_a, replace=False))
                    rr = evaluate(df, pb - rm_b, pa - rm_a, mname, rep, force)
                    if rr:
                        vals.append(rr["macro_f1"])
                        rows.append({"table": key, "model": mname, "scenario": tag,
                                     "condition": "drop_random_matched", "repeat": rep, **rr})
                if vals:
                    v = np.array(vals)
                    p_emp = ((v <= r["macro_f1"]).sum() + 1) / (len(v) + 1)
                    print(f"  {mname} [{tag}] drop_random median={np.median(v):.4f} "
                          f"5-95%={np.percentile(v, 5):.4f}-{np.percentile(v, 95):.4f} "
                          f"| random scores <= identity-drop: "
                          f"{int((v <= r['macro_f1']).sum())}/{len(v)} (p={p_emp:.5f})")
    t = pd.DataFrame(rows)
    t["n_repeats"] = N_REPEATS
    t["classes_seen"] = t["classes_seen"].apply(lambda c: "|".join(sorted(c)) if isinstance(c, set) else c)
    t.to_csv(OUT / "EXP_drift_control.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n=== summary ===")
    for (tk, m, sc), g in t.groupby(["table", "model", "scenario"]):
        rnd = g[g.condition == "drop_random_matched"]["macro_f1"]
        ident = g[g.condition == "drop_shared_identity"]["macro_f1"]
        allp = g[g.condition == "all_plants"]["macro_f1"]
        if len(rnd) and len(ident):
            print(f"{tk}/{m}/{sc}: all={allp.iloc[0]:.4f} identity-drop={ident.iloc[0]:.4f} "
                  f"random-drop central95%range=[{np.percentile(rnd, 2.5):.4f},{np.percentile(rnd, 97.5):.4f}] "
                  f"n={len(rnd)} identity-cost={(allp.iloc[0] - ident.iloc[0]) * 100:+.1f} pts "
                  f"random-cost={(allp.iloc[0] - np.median(rnd)) * 100:+.1f} pts "
                  f"classes={g[g.condition == 'drop_shared_identity'].n_classes.iloc[0]}")
    n_cells = int((t[t.condition == "drop_random_matched"]
                   .groupby(["table", "model", "scenario"]).size() > 0).sum())
    floor = 1.0 / (N_REPEATS + 1)
    print(f"\nresolution: {N_REPEATS} draws -> empirical p floor {floor:.5f}; "
          f"a Holm family of {n_cells} cells can reach no lower than {min(1.0, n_cells * floor):.4f}")
    print(f"\nDONE -> {OUT / 'EXP_drift_control.csv'}")
    run_class_size_controls()
    return 0


if __name__ == "__main__":
    sys.exit(main())
