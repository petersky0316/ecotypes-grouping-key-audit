"""Report specimen counts and worst-fold/any-fold exposure under grouping-key errors."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sim_keys import RATES, fragment_keys, make_data, merge_keys  # noqa: E402

OUT = HERE / "out"
N_FOLDS = 5


def straddle(plant, keys, seed):
    """Worst single-fold exposure and exposure across any assigned folds."""
    leaks = 0
    rows_at_risk = 0
    assignment = np.full(len(plant), -1, dtype=int)
    for fold, (tr, te) in enumerate(GroupKFold(N_FOLDS).split(np.empty((len(plant), 1)), None, keys)):
        assignment[te] = fold
        side = np.zeros(len(plant), np.int8)
        side[tr] = 1
        side[te] = 2
        t = pd.DataFrame({"p": plant, "s": side})
        t = t[t["s"] > 0]
        n = t.groupby("p")["s"].nunique()
        bad = set(n[n > 1].index)
        leaks = max(leaks, len(bad))
        rows_at_risk = max(rows_at_risk, int(t["p"].isin(bad).sum()))
    assert (assignment >= 0).all()
    counts = pd.DataFrame({"plant": plant, "fold": assignment}).groupby("plant").fold.nunique()
    any_fold = set(counts[counts > 1].index)
    plants = int(pd.unique(plant).size)
    return leaks, rows_at_risk, plants, len(any_fold), int(np.isin(plant, list(any_fold)).sum())


def main():
    grid = pd.read_csv(OUT / "SIM_keyintegrity.csv")
    rows = []
    for (d, tau, mname), g in grid.groupby(["d", "tau_over_sigma", "model"]):
        sep = float(g["sep_used"].iloc[0])
        for mode in ("fragment", "merge"):
            vals = []
            for q in RATES:
                acc = []
                for seed in (0, 1, 2):
                    X, y, plant, batch = make_data(d, tau, sep, seed)
                    keys = (fragment_keys(plant, batch, q, seed) if mode == "fragment"
                            else merge_keys(plant, q, seed))
                    keys = np.asarray(keys).astype(str)
                    n_keys = int(pd.unique(keys).size)
                    lk, rr, pl, any_plants, any_rows = straddle(plant, keys, seed)
                    acc.append({"n_keys": n_keys, "leaking_plants": lk, "plants": pl,
                                "rows_on_leaking_plants": rr, "rows": len(plant),
                                "any_fold_plants": any_plants, "any_fold_rows": any_rows})
                a = pd.DataFrame(acc).mean().to_dict()
                vals.append({"d": int(d), "tau_over_sigma": tau, "model": mname, "mode": mode,
                             "key_error_rate": q, "plants": int(round(a["plants"])),
                             "n_keys": int(round(a["n_keys"])),
                             "keys_minus_plants": int(round(a["n_keys"] - a["plants"])),
                             "leaking_plants": int(round(a["leaking_plants"])),
                             "leaking_plant_pct": round(100.0 * a["leaking_plants"] / a["plants"], 2),
                             "rows_on_leaking_plants": int(round(a["rows_on_leaking_plants"])),
                             "leaking_row_pct": round(100.0 * a["rows_on_leaking_plants"] / a["rows"], 2),
                             "any_fold_leaking_plants_mean": a["any_fold_plants"],
                             "any_fold_leaking_plant_pct": round(100.0 * a["any_fold_plants"] / a["plants"], 2),
                             "any_fold_leaking_row_pct": round(100.0 * a["any_fold_rows"] / a["rows"], 2)})
                print(f"  d={d} tau={tau} {mname:13s} {mode:8s} q={q:.2f} "
                      f"keys={vals[-1]['n_keys']} leak_plants={vals[-1]['leaking_plants']} "
                      f"({vals[-1]['leaking_plant_pct']}%) rows={vals[-1]['leaking_row_pct']}%")
            rows.extend(vals)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "SIM_keyintegrity_groups.csv", index=False)
    pd.set_option("display.width", 240)
    print("\n=== structure at full corruption (q=1.0) ===")
    print(t[t.key_error_rate == 1.0].drop_duplicates(["mode", "d"]).to_string(index=False))
    print("\n=== metric delta vs unit count (q=1.0) ===")
    m = t[t.key_error_rate == 1.0].merge(
        grid[grid.key_error_rate == 1.0][["d", "tau_over_sigma", "model", "mode",
                                          "delta_vs_clean_points"]],
        on=["d", "tau_over_sigma", "model", "mode"])
    print(m[["mode", "d", "tau_over_sigma", "model", "n_keys", "leaking_plant_pct",
             "delta_vs_clean_points"]].to_string(index=False))
    print(f"\nDONE -> {OUT / 'SIM_keyintegrity_groups.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
