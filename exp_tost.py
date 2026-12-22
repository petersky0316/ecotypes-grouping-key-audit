"""Partition-sensitivity equivalence analysis on each entire pooled feature table.

The Welch two-sample calculation summarizes randomized grouping conventions on the same finite
dataset. Its independence approximation does not turn partitions into biological replicates.
Outputs: out/EXP_equivalence.csv and out/EXP_equivalence_partitions.csv.
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exp import FEATS, build  # noqa: E402

OUT = HERE / "out"
NJOBS = int(os.environ.get("PHENO_NJOBS", "6"))
N_PARTS = 20
MARGIN = 0.02
TEST_FRAC = 0.2
warnings.filterwarnings("ignore")

MODELS = {
    "LR": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=s)),
    "RF": lambda s: RandomForestClassifier(n_estimators=200, n_jobs=NJOBS,
                                           max_features="sqrt", random_state=s),
}


def test_mask(groups, y, seed, frac=TEST_FRAC):
    """Hold out `frac` of the groups, stratified on each group's majority class."""
    maj = (pd.DataFrame({"g": groups, "y": y}).groupby("g")["y"]
           .agg(lambda s: s.value_counts().idxmax()))
    rng = np.random.default_rng(seed)
    hold = []
    for _, s in maj.groupby(maj):
        gs = np.array(s.index)
        k = max(1, int(round(frac * len(gs))))
        hold.extend(rng.choice(gs, size=k, replace=False).tolist())
    return pd.Series(groups).isin(hold).to_numpy()


def run_f1(X, y, groups, mk, seed):
    te = test_mask(groups, y, seed)
    m = mk(seed)
    m.fit(X[~te], y[~te])
    return float(f1_score(y[te], m.predict(X[te]), average="macro", zero_division=0))


def tost_two_sample(a, b, margin):
    """Welch approximation for partition-score samples; not biological-population inference."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    diff = mb - ma
    out = {"mean_plant": round(ma, 4), "mean_other": round(mb, 4),
           "diff_pts": round(diff * 100, 3), "sd_plant_pts": round(np.sqrt(va) * 100, 3),
           "sd_other_pts": round(np.sqrt(vb) * 100, 3)}
    se = np.sqrt(va / na + vb / nb)
    if se <= 0:
        return {**out, "se_pts": 0.0, "df": np.nan,
                "ci90_lo_pts": round(diff * 100, 3), "ci90_hi_pts": round(diff * 100, 3),
                "p_lower": float(diff <= -margin), "p_upper": float(diff >= margin),
                "tost_p": float(abs(diff) >= margin),
                "equivalent": bool(abs(diff) < margin), "degenerate_zero_variance": True}
    dof = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    p_lo = float(stats.t.sf((diff + margin) / se, dof))
    p_hi = float(stats.t.cdf((diff - margin) / se, dof))
    tcrit = float(stats.t.ppf(0.95, dof))
    return {**out, "se_pts": round(se * 100, 3), "df": round(dof, 1),
            "ci90_lo_pts": round((diff - tcrit * se) * 100, 3),
            "ci90_hi_pts": round((diff + tcrit * se) * 100, 3),
            "p_lower": p_lo, "p_upper": p_hi,
            "tost_p": max(p_lo, p_hi),
            "equivalent": bool(max(p_lo, p_hi) < 0.05), "degenerate_zero_variance": False}


def main():
    rows, partition_rows = [], []
    for key in ("raw", "cropped"):
        df = build(key)
        X, y = df[FEATS].to_numpy(float), df["class"].to_numpy()
        plant = df["plant_id"].astype(str).to_numpy()
        rep = (df["dataset"].astype(str) + "|" + df["class"].astype(str) + "|"
               + df["replicate"].astype(str)).to_numpy()
        pooled = (df["class"].astype(str) + "|" + df["replicate"].astype(str)).to_numpy()
        counts = {}
        print(f"\n### {key}: groups plant={len(set(plant))} rep_within={len(set(rep))} "
              f"rep_pooled={len(set(pooled))}")
        for tag, g in (("plant", plant), ("rep_within", rep), ("rep_pooled", pooled)):
            te = test_mask(g, y, 0)
            counts[tag] = (int(pd.unique(g[te]).size), int(te.sum()), len(set(g)))
            print(f"  {tag:11s} seed0 holdout: {counts[tag][0]}/{counts[tag][2]} groups, "
                  f"{counts[tag][1]} rows")
        for mname, mk in MODELS.items():
            vals = {}
            for tag, g in (("plant", plant), ("rep_within", rep), ("rep_pooled", pooled)):
                vals[tag] = [run_f1(X, y, g, mk, s) for s in range(N_PARTS)]
                partition_rows.extend({"table": key, "model": mname, "grouping": tag,
                                       "seed": s, "macro_f1": v}
                                      for s, v in enumerate(vals[tag]))
                print(f"  {key}/{mname}/{tag}: mean={np.mean(vals[tag]):.4f} "
                      f"sd={np.std(vals[tag], ddof=1):.4f}")
            for other in ("rep_within", "rep_pooled"):
                r = tost_two_sample(vals["plant"], vals[other], MARGIN)
                rows.append({"table": key, "model": mname, "contrast": f"{other}_minus_plant",
                             "n_parts": N_PARTS, "margin_pts": MARGIN * 100,
                             "holdout_groups_plant": counts["plant"][0],
                             "holdout_groups_other": counts[other][0],
                             "holdout_rows_plant": counts["plant"][1],
                             "holdout_rows_other": counts[other][1], **r})
                print(f"  -> {other} vs plant: diff={r['diff_pts']:+.3f} pts "
                      f"CI90[{r['ci90_lo_pts']:+.3f},{r['ci90_hi_pts']:+.3f}] "
                      f"TOST p={r['tost_p']} equivalent={r['equivalent']}")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "EXP_equivalence.csv", index=False)
    pd.DataFrame(partition_rows).to_csv(OUT / "EXP_equivalence_partitions.csv", index=False)
    pd.set_option("display.width", 260)
    print("\n=== equivalence summary ===")
    print(t.to_string(index=False))
    print(f"\nEquivalent cells: {int(t.equivalent.sum())}/{len(t)} at +/-{MARGIN * 100:.0f} pts")
    print(f"DONE -> {OUT / 'EXP_equivalence.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
