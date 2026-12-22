"""Detector census: what a downstream user can actually find, and what leaks anyway.

Ground truth = a physical plant (camera|rig|pot) whose frames land on more than one
part of a split. Each detector below is something a practitioner plausibly runs,
ordered by how little domain knowledge it needs. For every (table, split) we report
how many leaks each detector sees, so the gap between them is the paper's result.

Outputs: out/DIAG_detector_census.csv, out/DIAG_dup_detector_roc.csv
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit import OUT, load  # noqa: E402
from exp import FEATS, build  # noqa: E402

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


def parts_by_key():
    flat = {}
    for name in ("NEW25split", "NEW8split"):
        d = pd.read_csv(OUT / f"G1_flat_{name}.csv")
        d["part"] = d["part"].astype(str)
        flat[name] = {(c, rep): part for c, rep, part
                      in d[["class", "replicate", "part"]].itertuples(index=False, name=None)}
    return flat


def census(df, km):
    """Return (row-level frame with parts, ground-truth leaking plant ids)."""
    d = df.copy()
    d["part"] = [km.get((c, r)) for c, r in zip(d["class"], d["replicate"])]
    d = d.dropna(subset=["part"]).reset_index(drop=True)
    sides = d.groupby("plant_id")["part"].nunique()
    gt = set(sides[sides > 1].index)
    d["is_gt_leak"] = d["plant_id"].isin(gt)
    return d, gt


def detector_exact_features(d):
    """D1: byte-identical feature vector on two sides -- the classic dedup check."""
    hit_plants, hit_rows = set(), 0
    for vec, sub in d.groupby(FEATS, sort=False):
        if sub["part"].nunique() > 1 and len(sub) > 1:
            hit_plants.update(sub["plant_id"])
            hit_rows += len(sub)
    return hit_plants, hit_rows


def detector_dup_keys(d, cols):
    """D2/D3: duplicate join key across rows landing on different sides."""
    hit_plants, hit_rows = set(), 0
    g = d.groupby(cols, sort=False)
    for _, sub in g:
        if len(sub) > 1 and sub["part"].nunique() > 1:
            hit_plants.update(sub["plant_id"])
            hit_rows += len(sub)
    return hit_plants, hit_rows


def cross_side_nn(X, side_of, ref="train"):
    """Nearest cross-side neighbour distance for every row, in standardised space.

    Returns (query_rows, partner_rows, distances). Content-duplicate detectors are just a
    threshold on these distances, so one pass gives the whole ROC.
    """
    q = np.flatnonzero(side_of == ref)
    p = np.flatnonzero(side_of != ref)
    if len(q) < 2 or len(p) < 2:
        return q, p, np.array([])
    nn = NearestNeighbors(n_neighbors=1).fit(X[p])
    dist, idx = nn.kneighbors(X[q])
    return q, p[idx[:, 0]], dist[:, 0]


def label_free_threshold(X, side_of, ref="train"):
    """epsilon a user can set without knowing any ground truth: the median nearest
    neighbour distance *within* the reference side."""
    m = np.flatnonzero(side_of == ref)
    if len(m) < 3:
        return np.nan
    nn = NearestNeighbors(n_neighbors=2).fit(X[m])
    dist, _ = nn.kneighbors(X[m])
    return float(np.median(dist[:, 1]))


def roc_at(plants, gt, q_ref, p_idx, dist, eps):
    """Plants flagged when a content-duplicate detector fires at tolerance eps."""
    keep = dist <= eps
    flagged = set(plants[q_ref[keep]]) | set(plants[p_idx[keep]])
    return {"pairs_flagged": int(keep.sum()), "plants_flagged": len(flagged),
            "recall_pct": round(len(flagged & gt) / len(gt) * 100, 1) if gt else np.nan,
            "false_flag_plants": len(flagged - gt),
            "precision_pct": round(len(flagged & gt) / max(len(flagged), 1) * 100, 2)}


def split_free_signals(df, table):
    """D5/D6: computable before any split exists -- fragmentation and group collapse."""
    d = df.copy()
    d["rep_key"] = d["class"].astype(str) + "|" + d["replicate"].astype(str)
    per = d.groupby("plant_id")["rep_key"].nunique()
    frag = int((per > 1).sum())
    rows_frag = int(d["plant_id"].isin(per[per > 1].index).sum())
    return {"table": table, "plants": int(len(per)), "fragmented_plants": frag,
            "fragmentation_pct": round(frag / max(len(per), 1) * 100, 2),
            "rows_on_fragmented_plants": rows_frag,
            "n_rep_keys": int(d["rep_key"].nunique()),
            "merge_deficit_plants": int(len(per) - d["rep_key"].nunique()),
            "images_per_key_mean": round(len(d) / max(d["rep_key"].nunique(), 1), 2)}


def main():
    flat = parts_by_key()
    tables = {k: build(k) for k in ("raw", "cropped")}
    rows, ner = [], []
    for table, df in tables.items():
        sf = split_free_signals(df, table)
        for split, km in flat.items():
            d, gt = census(df, km)
            if not len(d):
                print(f"  {table}/{split}: 0 rows join the split -- skipped")
                continue
            n_gt_plants = len(gt)
            n_gt_rows = int(d["is_gt_leak"].sum())
            detectors = {
                "D1_exact_feature_vector": detector_exact_features(d),
                "D2_dup_dataset_filename": detector_dup_keys(d, ["dataset", "filename"]),
                "D3_dup_filename_any_dataset": detector_dup_keys(d, ["filename"]),
                "D4_dup_class_replicate_key": detector_dup_keys(d, ["class", "replicate"]),
            }
            for name, (hit, nr) in detectors.items():
                rows.append({"table": table, "split": split, "detector": name,
                             "leaking_plants_gt": n_gt_plants, "leaking_rows_gt": n_gt_rows,
                             "plants_flagged": len(hit), "rows_flagged": nr,
                             "plant_recall_pct": (round(len(hit & gt) / n_gt_plants * 100, 1)
                                                  if n_gt_plants else np.nan),
                             "false_flag_plants": len(hit - gt),
                             "needs_filename_schema": name != "D1_exact_feature_vector"})
            print(f"  {table}/{split}: GT {n_gt_plants} plants / {n_gt_rows} rows | "
                  + " ".join(f"{k.split('_')[0]}={len(h)}" for k, (h, _) in detectors.items()))

            X = StandardScaler().fit_transform(d[FEATS].to_numpy(float))
            plants = d["plant_id"].to_numpy()
            side = d["part"].to_numpy()
            q_ref, p_idx, dist = cross_side_nn(X, side)
            if len(dist) == 0:
                continue
            eps_lf = label_free_threshold(X, side)
            grid = {"eps_exact_0": 0.0, "eps_label_free_median": eps_lf}
            grid.update({f"eps_q{int(100 * qq)}": float(np.quantile(dist, qq))
                         for qq in (0.001, 0.01, 0.05, 0.25, 0.5)})
            for label, eps in grid.items():
                ner.append({"table": table, "split": split, "rule": label,
                            "eps": round(float(eps), 6),
                            "leaking_plants_gt": n_gt_plants,
                            **roc_at(plants, gt, q_ref, p_idx, dist, eps)})
        rows.append({"table": table, "split": "split_free", "detector": "D5_D6_identity_census",
                     **{k: v for k, v in sf.items() if k != "table"}})

    c = pd.DataFrame(rows)
    c.to_csv(OUT / "DIAG_detector_census.csv", index=False)
    n = pd.DataFrame(ner)
    n.to_csv(OUT / "DIAG_dup_detector_roc.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n=== detector census ===")
    print(c.to_string(index=False))
    print("\n=== content-duplicate detector ROC (no filenames used) ===")
    print(n.to_string(index=False))
    print(f"\nDONE -> {OUT / 'DIAG_detector_census.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
