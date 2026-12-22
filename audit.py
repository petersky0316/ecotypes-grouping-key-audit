"""Identity reconciliation and leakage audit for the Sarić et al. (2025) ecotype RGB repository.

Reads only the shipped feature tables, split configs and sample images.
Writes CSV evidence files to out/.
"""

import os
from pathlib import Path
import re
import sys
from collections import Counter, defaultdict

import json

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get(
    "ECOTYPES_REPO",
    str(HERE / "data" / "Computer_based_Recognition_of_Arabidopsis_thaliana_Ecotypes-master")))
if not REPO.is_dir():
    sys.exit(f"deposit not found at {REPO}\nset ECOTYPES_REPO to the checked-out "
             "Computer_based_Recognition_of_Arabidopsis_thaliana_Ecotypes directory")
FEAT = REPO / "code/02_data_complexity/01_extracted_features/internal_datasets"
SPLITS = REPO / "code/04_modelling/01_data_split_configs"
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

TABLES = {
    "raw": FEAT / "all_features_truncated.csv",
    "cropped": FEAT / "all_features_cropped_truncated.csv",
}

# NOTE: the trailing number in a filename is the replicate sequence, not a frame
# index; the time dimension is the acquisition date.
FNAME_RE = re.compile(
    r"^(?P<camera>\d+)_"
    r"(?P<y>\d{4})_(?P<mo>\d{2})_(?P<d>\d{2})_"
    r"(?P<h>\d{2})_(?P<mi>\d{2})_(?P<s>\d{2})-"
    r"(?P<slot>\d+-\d+)-(?P<rig>T[A-Z]\d+)-(?P<cam>RGB\d+)_"
    r"pot_(?P<pot>[A-Z]\d+)_"
    r"(?P<eco>.*?)-(?P<rep_seq>\d+)\.png$"
)


def parse_filenames(df: pd.DataFrame) -> pd.DataFrame:
    parsed = df["filename"].map(_parse_one)
    cols = ["camera", "stamp", "date", "slot", "rig", "cam", "pot", "eco", "rep_seq", "parsed"]
    for c in cols:
        df[c] = [p.get(c) if isinstance(p, dict) else None for p in parsed]
    df["plant_id"] = (df["camera"].astype(str) + "|" + df["rig"].astype(str)
                      + "|" + df["pot"].astype(str))
    return df


def _parse_one(name: str) -> dict:
    m = FNAME_RE.match(name)
    if not m:
        return {"parsed": False}
    g = m.groupdict()
    g["stamp"] = f"{g['y']}-{g['mo']}-{g['d']} {g['h']}:{g['mi']}:{g['s']}"
    g["date"] = f"{g['y']}-{g['mo']}-{g['d']}"
    g["parsed"] = True
    return g


def load(key: str) -> pd.DataFrame:
    df = pd.read_csv(TABLES[key])
    df["row_id"] = df.index
    return parse_filenames(df)


def w(df: pd.DataFrame, name: str) -> None:
    p = OUT / name
    df.to_csv(p, index=False)
    print(f"  wrote {p.name}: {len(df)} rows")


def audit_parse_coverage(tables):
    print("\n[A] filename parse coverage")
    rows = []
    for key, df in tables.items():
        rows.append({
            "table": key,
            "rows": len(df),
            "parsed": int(df["parsed"].sum()),
            "unparsed": int((~df["parsed"]).sum()),
            "cameras": df["camera"].nunique(),
            "pots": df["pot"].nunique(),
            "rigs": df["rig"].nunique(),
            "cams": df["cam"].nunique(),
            "classes": df["class"].nunique(),
            "replicates": df["replicate"].nunique(),
            "distinct_rep_seq": int(df["rep_seq"].nunique()),
            "distinct_dates": int(df["date"].nunique()),
        })
    w(pd.DataFrame(rows), "A1_parse_coverage.csv")


def audit_label_consistency(tables):
    print("\n[B] label consistency: filename ecotype vs class column")
    rows = []
    for key, df in tables.items():
        sub = df[df["parsed"]]
        mismatch = sub[sub["eco"].str.strip().str.lower() != sub["class"].astype(str).str.strip().str.lower()]
        rows.append({
            "table": key,
            "parsed_rows": len(sub),
            "eco_class_mismatch": len(mismatch),
            "classes_in_table": sub["class"].nunique(),
            "ecotypes_in_filenames": sub["eco"].nunique(),
        })
        if len(mismatch):
            w(mismatch[["filename", "dataset", "class", "eco", "replicate"]].drop_duplicates()
              .head(5000), f"B2_eco_class_mismatch_{key}.csv")
    w(pd.DataFrame(rows), "B1_ecotype_label_consistency.csv")


def audit_primary_keys(tables):
    print("\n[C] duplicated (dataset, filename) keys")
    for key, df in tables.items():
        dupmask = df.duplicated(["dataset", "filename"], keep=False)
        dup = df[dupmask].sort_values(["dataset", "filename"])
        if len(dup) == 0:
            print(f"  {key}: 0")
            continue
        grp = dup.groupby(["dataset", "filename"]).agg(
            n=("row_id", "size"),
            classes=("class", lambda s: "|".join(sorted(map(str, set(s))))),
            reps=("replicate", lambda s: "|".join(sorted(map(str, set(s))))),
            pots=("pot", lambda s: "|".join(sorted(map(str, set(s))))),
        ).reset_index()
        conflict = grp[(grp["classes"].str.contains(r"\|")) | (grp["reps"].str.contains(r"\|"))]
        print(f"  {key}: {len(dup)} rows over {len(grp)} keys, conflicting labels in {len(conflict)} keys")
        w(grp, f"C1_within_table_dupkeys_{key}.csv")


def audit_cross_dataset(tables):
    print("\n[D] cross-dataset acquisition identity reconciliation")
    for key, df in tables.items():
        a = df[df["dataset"] == "accessions_dataset1"]
        b = df[df["dataset"] == "accessions_dataset2"]
        shared = set(a["filename"]) & set(b["filename"])
        print(f"  {key}: shared filenames = {len(shared)}")
        if not shared:
            continue
        j = df[df["filename"].isin(shared)]
        piv = j.pivot_table(index="filename", columns="dataset",
                            values=["class", "replicate", "pot", "camera"], aggfunc="first")
        out = pd.DataFrame({
            "filename": piv.index,
            "class_d1": piv[("class", "accessions_dataset1")].values,
            "class_d2": piv[("class", "accessions_dataset2")].values,
            "rep_d1": piv[("replicate", "accessions_dataset1")].values,
            "rep_d2": piv[("replicate", "accessions_dataset2")].values,
            "pot_d1": piv[("pot", "accessions_dataset1")].values,
            "pot_d2": piv[("pot", "accessions_dataset2")].values,
        })
        out["class_changed"] = out["class_d1"].astype(str) != out["class_d2"].astype(str)
        out["rep_changed"] = out["rep_d1"].astype(str) != out["rep_d2"].astype(str)
        out["pot_changed"] = out["pot_d1"].astype(str) != out["pot_d2"].astype(str)
        summ = pd.DataFrame([{
            "table": key,
            "shared_filenames": len(out),
            "class_changed": int(out["class_changed"].sum()),
            "replicate_changed": int(out["rep_changed"].sum()),
            "pot_changed": int(out["pot_changed"].sum()),
            "all_three_stable": int((~out["class_changed"] & ~out["rep_changed"] & ~out["pot_changed"]).sum()),
        }])
        w(summ, f"D1_cross_dataset_summary_{key}.csv")
        w(out, f"D2_cross_dataset_conflicts_{key}.csv")

        # plant identity = camera + rig + pot : how many plants are re-labelled across datasets?
        plants = (j.assign(plant=j["plant_id"])
                    .groupby(["dataset", "plant"])
                    .agg(classes=("class", "nunique"), reps=("replicate", "nunique"))
                    .reset_index())
        cross = (plants.groupby("plant")
                       .agg(datasets=("dataset", "nunique"),
                            classes=("classes", "max"),
                            reps=("reps", "max"))
                       .reset_index())
        print(f"  {key}: plants spanning both datasets = {(cross['datasets'] == 2).sum()}, "
              f"plants with >1 class label = {(cross['classes'] > 1).sum()}")
        w(cross[cross["datasets"] == 2], f"D3_shared_plants_{key}.csv")


def audit_class_retention(tables):
    print("\n[E] class retention raw -> cropped")
    raw, crop = tables["raw"], tables["cropped"]
    r = raw.groupby("class").agg(raw_rows=("row_id", "size"),
                                 raw_reps=("replicate", "nunique"),
                                 raw_plants=("pot", "nunique")).reset_index()
    c = crop.groupby("class").agg(crop_rows=("row_id", "size"),
                                  crop_reps=("replicate", "nunique"),
                                  crop_plants=("pot", "nunique")).reset_index()
    m = r.merge(c, on="class", how="outer").fillna(0)
    m["dropped_in_cropped"] = m["crop_rows"] == 0
    m["retention_pct"] = (m["crop_rows"] / m["raw_rows"].replace(0, pd.NA) * 100).round(1)
    m = m.sort_values(["dropped_in_cropped", "raw_rows"], ascending=[False, False])
    w(m, "E1_class_retention.csv")
    print(f"  raw classes {raw['class'].nunique()} -> cropped classes {crop['class'].nunique()}, "
          f"dropped {int(m['dropped_in_cropped'].sum())}")
    print(f"  classes with <5 replicates in cropped: {(m['crop_reps'] < 5).sum()}")


def audit_time_series(tables):
    print("\n[F] replicate-label provenance and longitudinal coverage")
    rows = []
    series_rows = []
    for key, df in tables.items():
        p = df[df["parsed"]].copy()
        p["rep_from_name"] = "rep_" + p["rep_seq"].astype(str).str.zfill(2)
        agree = int((p["rep_from_name"] == p["replicate"]).sum())
        rows.append({
            "table": key,
            "parsed_rows": len(p),
            "rep_matches_filename_suffix": agree,
            "rep_disagrees": len(p) - agree,
            "agree_pct": round(agree / max(len(p), 1) * 100, 1),
        })
        g = (p.groupby(["dataset", "class", "replicate"])
              .agg(plants=("plant_id", "nunique"),
                   dates=("date", "nunique"),
                   rows=("row_id", "size"))
              .reset_index())
        g.insert(0, "table", key)
        series_rows.append(g)
    w(pd.DataFrame(rows), "F1_replicate_provenance.csv")
    ser = pd.concat(series_rows)
    w(ser, "F2_replicate_series.csv")
    summ = (ser.groupby(["table", "dataset"])
             .agg(replicates=("replicate", "size"),
                  plants_per_rep_max=("plants", "max"),
                  replicates_multi_plant=("plants", lambda s: int((s > 1).sum())),
                  mean_dates=("dates", "mean"),
                  min_dates=("dates", "min"),
                  zero_date=("dates", lambda s: int((s == 0).sum())))
             .reset_index())
    summ["mean_dates"] = summ["mean_dates"].round(2)
    w(summ, "F3_series_summary.csv")
    print(pd.DataFrame(rows).to_string(index=False))
    print(summ.to_string(index=False))


def audit_plant_leakage(tables):
    """A 'replicate-grouped' split is only plant-grouped if one physical plant maps
    to exactly one replicate label, and one replicate maps to exactly one plant."""
    print("\n[I] plant-level split leakage")
    flat = {}
    for f in ["NEW25split", "NEW8split"]:
        d = pd.read_csv(OUT / f"G1_flat_{f}.csv")
        flat[f] = {(r["class"], r["replicate"]): r["part"] for _, r in d.iterrows()}

    summary = []
    offenders = []
    for key, df in tables.items():
        p = df[df["parsed"]].copy()
        # plant -> replicate labels within a dataset
        pr = (p.groupby(["dataset", "plant_id"])
               .agg(replicates=("replicate", lambda s: "|".join(sorted(set(s)))),
                    n_rep=("replicate", "nunique"),
                    classes=("class", lambda s: "|".join(sorted(set(s)))),
                    rows=("row_id", "size"))
               .reset_index())
        bad = pr[pr["n_rep"] > 1]
        print(f"  {key}: plants={len(pr)}  plants with >1 replicate label={len(bad)}")
        w(pr, f"I1_plant_to_replicate_{key}.csv")

        rp = (p.groupby(["dataset", "class", "replicate"])
               .agg(plant_ids=("plant_id", lambda s: "|".join(sorted(set(s)))),
                    n_plant=("plant_id", "nunique")).reset_index())
        print(f"  {key}: (class,replicate) groups={len(rp)}  groups with >1 plant={int((rp['n_plant'] > 1).sum())}")
        w(rp, f"I2_replicate_to_plant_{key}.csv")

        for split, km in flat.items():
            m = p.copy()
            m["part"] = [km.get((c, r)) for c, r in zip(m["class"], m["replicate"])]
            joined = m.dropna(subset=["part"])
            # frames of the same physical plant landing in different splits
            g = joined.groupby(["dataset", "plant_id"])["part"].agg(lambda s: "|".join(sorted(set(s))))
            leak = g[g.str.contains(r"\|")]
            summary.append({
                "table": key, "split": split,
                "rows_total": len(m), "rows_joinable": len(joined),
                "join_pct": round(len(joined) / max(len(m), 1) * 100, 1),
                "plants_joined": len(g),
                "plants_split_across_parts": len(leak),
            })
            if len(leak):
                for pid, parts in leak.items():
                    sub = joined[(joined["plant_id"] == pid)]
                    offenders.append({"table": key, "split": split, "plant_id": pid, "parts": parts,
                                      "class": sub["class"].iloc[0], "rows": len(sub),
                                      "replicates": "|".join(sorted(set(sub["replicate"])))})
    w(pd.DataFrame(summary), "I3_split_join_leakage.csv")
    if offenders:
        w(pd.DataFrame(offenders), "I4_plant_split_offenders.csv")
    print(pd.DataFrame(summary).to_string(index=False))


def audit_splits():
    print("\n[G] split config integrity")
    rows = []
    keymap = {}
    for f in ["NEW25split.json", "NEW8split.json"]:
        d = json.load(open(SPLITS / f))
        pairs = [(cls, rep, lab) for cls, v in d.items() for rep, lab in v.items()]
        reps = sorted({rep for _, rep, _ in pairs})
        lab_per_pair = defaultdict(set)
        for cls, rep, lab in pairs:
            lab_per_pair[(cls, rep)].add(lab)
        multi = {k: v for k, v in lab_per_pair.items() if len(v) > 1}
        cls_per_rep = defaultdict(set)
        for cls, rep, _ in pairs:
            cls_per_rep[rep].add(cls)
        rows.append({
            "split": f,
            "classes": len(d),
            "rep_labels": len(reps),
            "class_rep_pairs": len(pairs),
            "pairs_with_conflicting_label": len(multi),
            "max_classes_per_rep_label": max(len(v) for v in cls_per_rep.values()),
            "train": sum(1 for *_, l in pairs if l == "train"),
            "valid": sum(1 for *_, l in pairs if l == "valid"),
            "test": sum(1 for *_, l in pairs if l == "test"),
        })
        keymap[f] = {(c, r): l for c, r, l in ((c, r, l) for c, r, l in pairs)}
        flat = pd.DataFrame([{"split": f, "class": c, "replicate": r, "part": l} for c, r, l in pairs])
        w(flat, f"G1_flat_{f.replace('.json','')}.csv")
    w(pd.DataFrame(rows), "G2_split_integrity.csv")
    print(pd.DataFrame(rows).to_string(index=False))

    # join split keys against the feature tables
    joins = []
    for key, df in {**{k: pd.read_csv(TABLES[k]) for k in TABLES}}.items():
        for f, km in keymap.items():
            hit = sum(1 for c, r in zip(df["class"], df["replicate"]) if (c, r) in km)
            joins.append({"table": key, "split": f, "rows": len(df),
                          "rows_joinable": hit, "join_pct": round(hit / len(df) * 100, 1)})
    w(pd.DataFrame(joins), "G3_split_join_coverage.csv")
    print(pd.DataFrame(joins).to_string(index=False))


def audit_sample_images():
    print("\n[H] shipped sample images")
    rows = []
    for p in sorted((REPO / "data").iterdir()):
        if not p.is_dir():
            continue
        for sub in sorted(p.iterdir()):
            dirs = [d.name for d in sub.iterdir() if d.is_dir()]
            pngs = list(sub.rglob("*.png"))
            ids = {d.name for d in sub.iterdir() if d.is_dir()}
            rows.append({"dataset_dir": p.name, "level2": sub.name,
                         "plant_dirs": len(ids), "pngs": len(pngs)})
    t = pd.DataFrame(rows)
    w(t, "H1_sample_inventory.csv")
    print(t.to_string(index=False))


def audit_merged_pool(tables):
    """The shipped splits key on (class, replicate). Replicate labels are dataset-local,
    so pooling the two datasets re-labels the same physical plant. Test whether that
    puts one plant on both sides of the split."""
    print("\n[J] merged-pool leakage and split coverage")
    flat = {}
    for f in ["NEW25split", "NEW8split"]:
        d = pd.read_csv(OUT / f"G1_flat_{f}.csv")
        flat[f] = {(r["class"], r["replicate"]): r["part"] for _, r in d.iterrows()}

    cov, leak = [], []
    for key, df in tables.items():
        p = df[df["parsed"]].copy()
        for split, km in flat.items():
            p["part"] = [km.get((c, r)) for c, r in zip(p["class"], p["replicate"])]

            # coverage, split by dataset and by class
            for ds, sub in p.groupby("dataset"):
                known = sub["part"].notna()
                cov.append({"table": key, "split": split, "dataset": ds,
                            "rows": len(sub), "assigned": int(known.sum()),
                            "unassigned": int((~known).sum()),
                            "assigned_pct": round(known.mean() * 100, 1),
                            "classes_present": sub["class"].nunique(),
                            "classes_assigned": sub.loc[known, "class"].nunique()})

            asg = p.dropna(subset=["part"])
            if not len(asg):
                continue
            g = asg.groupby("plant_id")["part"].agg(lambda s: "|".join(sorted(set(s))))
            bad = g[g.str.contains(r"\|")].reset_index()
            bad.columns = ["plant_id", "parts"]
            bad.insert(0, "table", key)
            bad.insert(1, "split", split)
            detail = bad.merge(asg.drop_duplicates(["plant_id"])[
                ["plant_id", "class", "dataset", "replicate", "part", "pot", "camera"]],
                on="plant_id", how="left")
            detail = detail.rename(columns={"dataset": "dataset_first",
                                            "replicate": "replicate_first"})
            nplants = g.shape[0]
            rows_at_risk = int(asg["plant_id"].isin(bad["plant_id"]).sum())
            leak.append({"table": key, "split": split,
                         "plants_assigned": nplants,
                         "plants_on_both_sides": len(bad),
                         "plant_leak_pct": round(len(bad) / max(nplants, 1) * 100, 2),
                         "rows_on_leaking_plants": rows_at_risk,
                         "rows_assigned": len(asg)})
            if len(bad):
                detail.to_csv(OUT / f"J2_merged_leak_detail_{key}_{split}.csv", index=False)
                print(f"  {key}/{split}: {len(bad)}/{nplants} plants on both sides "
                      f"({rows_at_risk} rows)")
    w(pd.DataFrame(cov), "J1_split_coverage_by_dataset.csv")
    w(pd.DataFrame(leak), "J2_merged_pool_leakage.csv")
    print(pd.DataFrame(leak).to_string(index=False))


def main():
    tables = {k: load(k) for k in TABLES}
    audit_parse_coverage(tables)
    audit_label_consistency(tables)
    audit_primary_keys(tables)
    audit_cross_dataset(tables)
    audit_class_retention(tables)
    audit_time_series(tables)
    audit_splits()
    audit_plant_leakage(tables)
    audit_merged_pool(tables)
    audit_sample_images()
    print("\nDONE")


if __name__ == "__main__":
    sys.exit(main())
