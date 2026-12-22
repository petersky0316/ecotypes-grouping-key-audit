"""The remaining statistics: calibration of the simulation against the measured tables, the
sample-size requirement that follows from the design effect, and multiplicity control.

Three separate questions, all answerable from artefacts already on disk:

  [1] SIM-vs-MEASURED. The audited tables have 9 shipped features and 14.45% (cropped) /
      0.17% (raw) of plants carrying a split key. The fragmentation simulation has a cell at
      exactly d=9, so it produces a *prediction* for the inflation the real tables should show.
      A simulation that only reproduces a sign is a story; one that lands on the measured
      magnitude at the matched dimension is a calibration.

  [2] HOW MANY PLANTS. The cluster-bootstrap CI width scales with 1/sqrt(plants) once frames stop
      mattering. Fit the measured width-vs-plant curve and invert it for a +/-2 pt interval, then
      compare with what the shipped tables actually offer.

  [3] MULTIPLICITY. Several families of tests were run; each family gets Holm-Bonferroni within
      itself (not across families, which would mix incompatible nulls).

Output: out/FINAL_sim_vs_measured.csv, FINAL_precision.csv, FINAL_multiplicity.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
D_REAL = 9          # the shipped feature table has 9 scalar columns
TOL = 2.0           # percentage points, the precision the paper asks of a macro-F1


def rd(name):
    p = OUT / name
    return pd.read_csv(p) if p.exists() else None


def interp_at(q, xs, ys):
    """Linear interpolation of delta(q) through the simulated grid points."""
    return float(np.interp(q, xs, ys))


def part1():
    p = rd("EXP_protocol.csv")
    s = rd("SIM_keyintegrity.csv")
    g = rd("SIM_keyintegrity_groups.csv")
    if p is None or s is None:
        print("[1] skipped (missing input)")
        return None
    rows = []
    cells = []
    for table in ("raw", "cropped"):
        sub = p[p.table == table]
        if not len(sub):
            continue
        # observed share of plants whose identity is split across the pooled key
        frac = {"raw": 0.0017, "cropped": 0.1445}[table]
        for mname in sub.model.unique():
            a = sub[(sub.grouping == "rep_pooled") & (sub.model == mname)]["macro_f1"]
            b = sub[(sub.grouping == "rep_within") & (sub.model == mname)]["macro_f1"]
            sa = sub[(sub.grouping == "rep_pooled") & (sub.model == mname)]["sd_f1"]
            sb = sub[(sub.grouping == "rep_within") & (sub.model == mname)]["sd_f1"]
            if not len(a) or not len(b):
                continue
            meas = float(a.iloc[0] - b.iloc[0]) * 100
            sdmeas = float(np.hypot(sa.iloc[0], sb.iloc[0])) * 100
            mm = {"RF": "RF_highcap", "LR": "LR_lowcap", "HGB": None}.get(mname)
            pred = {}
            if mm:
                q = s[(s.model == mm) & (s["mode"] == "fragment")]
                for (d, tau), gg in q.groupby(["d", "tau_over_sigma"]):
                    gg = gg.sort_values("key_error_rate")
                    pred[f"d{int(d)}_tau{tau}"] = interp_at(frac, gg.key_error_rate.to_numpy(),
                                                             gg.delta_vs_clean_points.to_numpy())
            inside = [k for k, v in pred.items() if abs(v - meas) <= max(sdmeas, 1.0)]
            tol = max(sdmeas, 1.0)
            for k, v in sorted(pred.items()):
                cells.append({"table": table, "model": mname, "cell": k,
                              "pred_pts": round(v, 2), "meas_pts": round(meas, 2),
                              "meas_sd_pts": round(sdmeas, 2), "tol_pts": round(tol, 2),
                              "within": bool(abs(v - meas) <= tol)})
            rows.append({"table": table, "model": mname, "fragmented_plant_frac": frac,
                         "measured_pooled_minus_within_pts": round(meas, 2),
                         "measured_sd_pts": round(sdmeas, 2),
                         "pred_matched_d9_pts": (round(pred.get("d9_tau1.0", np.nan), 2)
                                                 if pred else np.nan),
                         "pred_min_pts": round(min(pred.values()), 2) if pred else np.nan,
                         "pred_max_pts": round(max(pred.values()), 2) if pred else np.nan,
                         "pred_cells": len(pred),
                         "cells_within_sd": len(inside),
                         "calibrated": bool(pred and len(inside) >= 1)})
    t = pd.DataFrame(rows)
    if len(t):
        t.to_csv(OUT / "FINAL_sim_vs_measured.csv", index=False)
    ct = pd.DataFrame(cells)
    if len(ct):
        ct.to_csv(OUT / "FINAL_sim_cells.csv", index=False)
        for table in sorted(ct.table.unique()):
            for mname in sorted(ct.model.unique()):
                c = ct[(ct.table == table) & (ct.model == mname)]
                if not len(c):
                    continue
                print(f"[1 cells] {table}/{mname}: measured {c.meas_pts.iloc[0]:+.2f}"
                      f"+/-{c.meas_sd_pts.iloc[0]:.2f}, tol {c.tol_pts.iloc[0]:.2f}; "
                      + " ".join(f"{r.cell}={r.pred_pts:+.2f}"
                                f"{'*' if r.within else ''}" for r in c.itertuples())
                      + f" -> {int(c.within.sum())}/{len(c)} cells inside tolerance")
    return t


def part2():
    c = rd("SIM_coverage.csv")
    knn = rd("SIM_coverage_knn.csv")
    if knn is None and c is not None:
        print("[2] WARNING: SIM_coverage_knn.csv is missing, so the KNN arm is absent from the "
              "coverage fits; this is a dropped wave, not a null result")
    if c is not None and knn is not None:
        c = pd.concat([c, knn], ignore_index=True)
    e = rd("EXP_confidence_intervals.csv")
    if c is None:
        print("[2] skipped (missing SIM_coverage.csv)")
        return None
    rows = []
    for (model, scheme), gg in c.groupby(["model", "scheme"]):
        gg = gg.sort_values("k_plants")
        x, w = gg.k_plants.to_numpy(float), gg.mean_ci_width.to_numpy(float)
        ok = (w > 0) & (x > 0)
        x, w = x[ok], w[ok]
        if len(x) < 3:
            continue
        # log-log slope: width ~ A * plants^b
        b, la = np.polyfit(np.log(x), np.log(w), 1)
        a = np.exp(la)
        target = 2 * TOL / 100.0
        need = float(np.exp((np.log(target) - np.log(a)) / b)) if b < 0 else np.nan
        rows.append({"model": model, "scheme": scheme, "power_law_exponent": round(float(b), 3),
                     "A": round(float(a), 4),
                     "plants_for_pm2pts": int(round(need)) if need == need else np.nan,
                     "plants_for_pm2pts_in_sampled_range": bool(x.min() <= need <= x.max())
                     if need == need else False,
                     "observed_width_at_max_k": round(float(w[-1]), 4),
                     "max_k_sampled": int(x[-1])})
    t = pd.DataFrame(rows)
    if len(t):
        need_c = t[t.scheme == "cluster"].set_index("model").plants_for_pm2pts
        col = []
        for sch, mdl, v in zip(t.scheme, t.model, t.plants_for_pm2pts):
            cneed = need_c.get(mdl)
            ok = (v == v) and v > 0 and cneed == cneed
            col.append(round(float(cneed) / float(v), 1) if (sch == "iid" and ok) else np.nan)
        t["iid_understates_cluster_x"] = col
    if e is not None and len(t):
        real = e[["table", "scheme", "n_units", "ci_width"]].copy()
        real = real[real.n_units.notna()]
        rows2 = []
        # The test partition is counted in *frames* by the iid scheme and in *plants* by the
        # cluster scheme, so a plant requirement can only be compared against the plant count.
        plants_by_table = {str(x["table"]): int(x["n_units"]) for _, x in real.iterrows()
                           if "cluster" in str(x["scheme"])}
        need_by_scheme = {}
        for _, r in real.iterrows():
            want = "cluster" if "cluster" in str(r["scheme"]) else "iid"
            m = t[t.scheme == want]
            # the most conservative curve (largest plant requirement) over models
            need = float(pd.to_numeric(m.plants_for_pm2pts, errors="coerce").max())
            rng = sorted(pd.to_numeric(m.plants_for_pm2pts, errors="coerce").dropna())
            need_by_scheme[want] = need
            npl = plants_by_table.get(str(r["table"]), np.nan)
            rows2.append({"model": "max over models", "scheme": want,
                          "power_law_exponent": np.nan, "A": np.nan,
                          "plants_for_pm2pts": int(round(need)),
                          "plants_for_pm2pts_in_sampled_range": False,
                          "observed_width_at_max_k": np.nan, "max_k_sampled": np.nan,
                          "table": r["table"], "scheme_label": r["scheme"],
                          "units_in_test_partition": int(r["n_units"]),
                          "unit_kind": "frames" if want == "iid" else "plants",
                          "plants_in_test_partition": npl,
                          "measured_ci_width": round(float(r["ci_width"]), 4),
                          "plants_for_pm2pts_from_curve": int(round(need)),
                          "curve_range_pts": [int(x) for x in rng],
                          "shortfall_factor": (round(need / float(npl), 1)
                                              if want == "cluster" and npl == npl and need == need
                                              else np.nan),
                          "iid_curve_understates_cluster_x": (
                              round(need_by_scheme.get("cluster", np.nan) / need, 1)
                              if want == "iid" and need == need and need > 0 else np.nan)})
        t = pd.concat([t, pd.DataFrame(rows2)], axis=0)
    t.to_csv(OUT / "FINAL_precision.csv", index=False)
    return t


def holm(pvals, names):
    """Holm-Bonferroni step-down; returns adjusted p (monotone, capped at 1)."""
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * float(pvals[i])
        running = max(running, val)
        adj[i] = min(1.0, running)
    return {names[i]: float(adj[i]) for i in range(m)}


def part3():
    fams = {}
    print("[3] paired plantwise sign counts are descriptive: macro-F1 does not "
          "decompose additively over plants, so no macro-F1 sign-test family is reported")
    dr = rd("EXP_drift_class_size_control.csv")
    if dr is not None:
        names, pv = [], []
        for (tk, m, sc), gg in dr.groupby(["table", "model", "scenario"]):
            rnd = gg[gg.condition == "drop_random_class_size_matched"]
            idd = gg[gg.condition == "drop_shared_identity"]
            assert len(rnd) > 0 and len(idd) == 1
            for col in ("n_train_plants", "n_test_plants", "n_classes"):
                assert rnd[col].eq(idd[col].iloc[0]).all(), (m, col)
            worse = int(rnd.macro_f1.le(idd.macro_f1.iloc[0]).sum())
            names.append(f"{tk}/{m}/{sc}")
            pv.append((worse + 1) / (len(rnd) + 1))
        assert len(names) == 2, names
        fams["identity_drop_vs_class_size_matched_random"] = holm(np.array(pv), names)
        print("[3] legacy removal controls are descriptive only: final plant counts are unmatched")
    else:
        print("[3] strict removal-control family omitted: missing class-size-matched input")
    eq = rd("EXP_equivalence.csv")
    if eq is not None and "tost_p" in eq:
        fams["equivalence_TOST"] = holm(eq.tost_p.to_numpy(float),
                                        (eq.table + "/" + eq.model + "/" + eq.contrast).tolist())
    if not fams:
        print("[3] skipped (no test families yet)")
        return None
    rows = [{"family": f, "test": k, "p_adj_holm": v, "survives_holm_005": v < 0.05}
            for f, d in fams.items() for k, v in d.items()]
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "FINAL_multiplicity.csv", index=False)
    return t


def main():
    pd.set_option("display.width", 250)
    t1 = part1()
    print("\n=== [1] simulation calibrated against the measured tables (d_real=9) ===")
    print(t1.to_string(index=False) if t1 is not None and len(t1) else "n/a")

    t2 = part2()
    print("\n=== [2] precision curve and where the real tables sit ===")
    print(t2.to_string(index=False) if t2 is not None and len(t2) else "n/a")

    t3 = part3()
    print("\n=== [3] Holm-adjusted p by family ===")
    if t3 is not None:
        for f, gg in t3.groupby("family"):
            print(f"\n-- {f}: {int(gg['survives_holm_005'].sum())}/{len(gg)} survive")
            print(gg.sort_values("p_adj_holm").head(12).to_string(index=False))
    print("\nDONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
