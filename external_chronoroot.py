"""Identity census on an independent public dataset: ChronoRoot 2.0 (Arabidopsis, 2D temporal).

The deposit describes the 911 Arabidopsis frames as expert-annotated *infrared* images used for
multi-class segmentation; a pixel probe of the released PNGs confirms single-channel (mode "L")
3280x2464 frames. Modality, task and publisher therefore all differ from the audited Sarić tables.

Purpose is not to re-litigate this benchmark but to test whether the failure mode found in the
Sarić et al. tables is dataset-specific:

    is the grouping key of a published split a unique identifier of the physical specimen?

ChronoRoot2's own released splitting code (segmentationApp/trainerOrganization/
CreateArabidopsisDataset.ipynb, quoted below) assigns a fold per *case folder*, 70/10/20 within
each major category after random.shuffle, and forces every "MultipleVids" case to train:

    parts = folder_id.split('_'); category = parts[3]        # Etiolation/Germination/ManyRoots/Roots
    multiplevids_folders -> train_folders (always)
    random.shuffle(other_folders); n_train=int(.7n); n_val=int(.1n); rest test

So the audit reduces to: do two case folders ever describe the same acquisition? Files are matched
on (name, size) because the archive is read without extraction; a name+size collision is a proxy for
the same image, and the timestamps in these names are second-resolution capture times.

Outputs: out/EXT_chronoroot_census.csv, out/EXT_chronoroot_collisions.csv
"""

import collections
import os
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("CHRONOROOT_DIR", str(HERE / "data" / "chronoroot2")))
_missing = [n for n in ("ArabidopsisDataset.zip", "TomatoDataset.zip") if not (SRC / n).is_file()]
if _missing:
    sys.exit(f"ChronoRoot 2.0 archives not found in {SRC}: {_missing}\n"
             "set CHRONOROOT_DIR to the GigaDB 10.5524/102804 download directory")
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
SEED = 42
CATS = ("Etiolation", "Germination", "ManyRoots", "Roots")


def cases_from_zip(zf, root):
    """(category, group_folder, sub_folder) -> {filename: size}."""
    rows = []
    for info in zf.infolist():
        n = info.filename
        if info.is_dir() or not n.lower().endswith(".png"):
            continue
        parts = n.split("/")
        if len(parts) < 5 or parts[0] != root:
            continue
        cat, grp, sub = parts[1], parts[2], "/".join(parts[3:-1])
        if cat not in CATS:
            continue
        rows.append({"category": cat, "group": grp, "sub": sub,
                     "case": f"{cat}|{grp}|{sub}", "file": parts[-1], "size": info.file_size})
    return pd.DataFrame(rows)


def released_split(cases):
    """Count-matched split-rule replay; original folder ordering is unavailable."""
    import random

    def one(order_key):
        tr, va, te = [], [], []
        for cat in CATS:
            f = sorted(cases[cases.category == cat]["case"].unique(), key=order_key)
            mv = [x for x in f if "MultipleVids" in x]
            other = [x for x in f if "MultipleVids" not in x]
            tr += mv
            rnd = random.Random(f"{SEED}|{cat}")
            rnd.shuffle(other)
            n_tr = int(0.7 * len(other))
            n_va = int(0.1 * len(other))
            tr += other[:n_tr]
            va += other[n_tr:n_tr + n_va]
            te += other[n_tr + n_va:]
        return set(tr), set(va), set(te)

    # the walk order that fed random.shuffle is not recoverable, so membership is a faithful
    # replay of the *rule* rather than the released file list; the collision counts below are
    # reported per replay and the structural columns are order-free
    tr, va, te = one(lambda c: c)
    return tr, va, te


def main():
    rows, coll, taxo = [], [], []
    for name, root in (("ArabidopsisDataset.zip", "ArabidopsisDataset"),
                       ("TomatoDataset.zip", "TomatoDataset")):
        zf = zipfile.ZipFile(SRC / name)
        d = cases_from_zip(zf, root)
        if not len(d):
            print(f"  {name}: no PNG cases found -- skipped")
            continue
        # probe the released pixels so "infrared / single-channel" is a measurement, not a quote
        try:
            from PIL import Image
            modes = collections.Counter()
            for n in [i.filename for i in zf.infolist()
                      if i.filename.lower().endswith(".png") and root in i.filename][:60]:
                with Image.open(zf.open(n)) as im:
                    modes[(im.mode, im.size)] += 1
            print(f"  pixel probe: {len(modes)} distinct (mode,size) over {sum(modes.values())} frames: "
                  + ", ".join(f"{k}x{v}" for k, v in modes.most_common(3)))
        except Exception as e:                                    # probe is diagnostic only
            print(f"  pixel probe skipped: {type(e).__name__}: {e}")
        cases = d.groupby("case")
        n_cases = cases.ngroups
        n_files = len(d)
        n_groups = int(d.groupby(["category", "group"]).ngroups)
        print(f"\n### {name}: {n_files} images / {n_cases} cases / {n_groups} group folders "
              f"({d.category.nunique()} categories)")

        # 1. how many cases does one group folder generate?
        per_grp = d.groupby(["category", "group"])["case"].nunique()
        # 2. cross-case filename+size collisions == one image shipped under several keys
        key = d["file"] + "|" + d["size"].astype(str)
        by_key = collections.defaultdict(set)
        for k, c in zip(key, d["case"]):
            by_key[k].add(c)
        dup = {k: v for k, v in by_key.items() if len(v) > 1}
        hit_cases = {c for v in dup.values() for c in v}
        # 3. same image name in two *group* folders (stronger: same acquisition, different key)
        by_grp = collections.defaultdict(set)
        for k, (cat, g) in zip(key, zip(d["category"], d["group"])):
            by_grp[k].add((cat, g))
        dup_grp = {k: v for k, v in by_grp.items() if len(v) > 1}

        tr, va, te = released_split(d[["case", "category"]].drop_duplicates())
        dup_holdout = len([c for c in hit_cases if c in (va | te)])

        # 4. the Sarić failure mode: one physical acquisition carries several split keys.
        #    A case-level split can put two cases of the same group folder on opposite sides.
        side = {**{c: "train" for c in tr}, **{c: "val" for c in va}, **{c: "test" for c in te}}
        grp_sides = collections.defaultdict(set)
        grp_cases = collections.defaultdict(set)
        for c in d["case"].unique():
            g = "|".join(c.split("|")[:2])
            grp_sides[g].add(side[c])
            grp_cases[g].add(c)
        multi = {g: v for g, v in grp_cases.items() if len(v) > 1}
        strad = {g: v for g, v in grp_sides.items() if len(v) > 1}
        # any-order exposure: a group with k non-MultipleVids cases straddles with probability
        # 1 - (0.7^k + 0.1^k + 0.2^k) under the released 70/10/20 rule
        exp_straddle = 0.0
        for g, cs in multi.items():
            nonmv = [c for c in cs if "MultipleVids" not in c]
            k = len(nonmv)
            if k > 1 and nonmv:
                exp_straddle += 1.0 - (0.7 ** k + 0.1 ** k + 0.2 ** k)
        cases_on_straddling = len({c for g in strad for c in grp_cases[g]})
        for g in sorted(strad):
            coll.append({"kind": "one_acquisition_several_keys", "dataset": root, "file": g,
                         "cases": " + ".join(sorted(grp_cases[g])),
                         "sides": "|".join(sorted(grp_sides[g]))})
        # 5. what *kind* of acquisition unit is each folder? the released tree uses two naming
        #    schemes and they do not mean the same thing: camN subfolders are several camera views
        #    of one specimen, numeric subfolders are several specimens in one imaging session.
        def _sub_kind(s):
            if re.fullmatch(r"cam\d+", s, re.I):
                return "camN"
            if re.fullmatch(r"\d+", s):
                return "numeric"
            if re.fullmatch(r"\d+\s+\S+", s):
                return "numeric+label"
            return "named"

        def _folder_pattern(g):
            if re.fullmatch(r"rpi\d+_old", g):
                return "rpiNN_old"
            if re.search(r"\d{4}-\d{2}", g):
                return "timestamped"
            return "other"

        dd = d.copy()
        dd["sub_kind"] = dd["sub"].map(_sub_kind)
        dd["folder_pattern"] = dd["group"].map(_folder_pattern)
        for (cat, g), u in dd.groupby(["category", "group"]):
            key = f"{cat}|{g}"
            taxo.append({"dataset": root, "category": cat, "folder": g,
                         "sub_kind": "|".join(sorted(u.sub_kind.unique())),
                         "folder_pattern": u.folder_pattern.iloc[0],
                         "mixed_sub_kind": int(u.sub_kind.nunique() > 1),
                         "n_cases": u["case"].nunique(), "n_images": len(u),
                         "straddling": int(key in strad),
                         "sides": "|".join(sorted(grp_sides.get(key, ())))})
        _k = dd.groupby(["category", "group"])["sub_kind"].nunique()
        print(f"  sub-kind taxonomy: {(int(_k.min()) == 1)} units single-kind, "
              f"{len(_k)} units, {dd.sub_kind.nunique()} kinds "
              f"{dict(dd.groupby(dd.sub_kind)['case'].nunique())}")

        # a collision pair leaks iff at least one member is train and another is val/test
        pairs_leak = 0
        for k, v in dup.items():
            sides = {"train" if c in tr else ("val" if c in va else "test") for c in v}
            if "train" in sides and len(sides) > 1:
                pairs_leak += 1
                coll.append({"kind": "duplicate_image", "dataset": root, "file": k,
                             "cases": " + ".join(sorted(v)),
                             "sides": "|".join(sorted(sides))})

        rows.append({"dataset": root, "images": n_files, "cases": n_cases,
                     "group_folders": n_groups,
                     "cases_per_group_mean": round(n_cases / n_groups, 2),
                     "cases_per_group_max": int(per_grp.max()),
                     "duplicate_image_keys": len(dup),
                     "cases_holding_a_duplicate": len(hit_cases),
                     "case_pct_with_duplicate": round(100.0 * len(hit_cases) / n_cases, 2),
                     "duplicates_across_group_folders": len(dup_grp),
                     "dup_cases_in_holdout_replay": dup_holdout,
                     "groups_with_several_cases": len(multi),
                     "groups_straddling_folds": len(strad),
                     "group_straddle_pct": round(100.0 * len(strad) / max(len(grp_cases), 1), 1),
                     "cases_on_straddling_groups": cases_on_straddling,
                     "case_pct_on_straddling_groups": round(100.0 * cases_on_straddling / n_cases, 1),
                     "expected_straddling_groups_any_order": round(exp_straddle, 1),
                     "collision_pairs_reconstructed_train_vs_holdout": pairs_leak,
                     "holdout_share_of_non_mv_cases": 0.30,
                     "train_cases": len(tr), "val_cases": len(va), "test_cases": len(te)})

    t = pd.DataFrame(rows)
    t.to_csv(OUT / "EXT_chronoroot_census.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== external identity census ===")
    print(t.to_string(index=False))
    c = pd.DataFrame(coll)
    if len(c):
        c.to_csv(OUT / "EXT_chronoroot_collisions.csv", index=False)
        print(f"\ncollision detail rows: {len(c)} -> {OUT / 'EXT_chronoroot_collisions.csv'}")
        print(c.head(12).to_string(index=False))
    tx = pd.DataFrame(taxo)
    if len(tx):
        tx.to_csv(OUT / "EXT_chronoroot_taxonomy.csv", index=False)
        print(f"\n=== acquisition-unit taxonomy ({len(tx)} units) ===")
        for ds, g in tx.groupby("dataset", sort=False):
            piv = g.groupby("sub_kind").agg(units=("folder", "size"), straddling=("straddling", "sum"),
                                            images=("n_images", "sum"), cases=("n_cases", "sum"))
            print(f"{ds}: mixed-sub-kind units={int(g.mixed_sub_kind.sum())}, "
                  f"names in >1 category={len(g) - g.folder.nunique()}")
            print(piv.to_string())
        print(f"\nDONE -> {OUT / 'EXT_chronoroot_taxonomy.csv'}")
    print(f"\nDONE -> {OUT / 'EXT_chronoroot_census.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
