"""Render the paper's 10 figures and 6 tables from out/*.csv.

Every panel recomputes the numbers it draws and prints them, so a claim that no
longer matches the artefacts fails visibly at render time instead of silently.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
FIG = ROOT / "figs"
TAB = FIG / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5,
    "axes.titlesize": 10, "axes.labelsize": 9.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True,
    "grid.alpha": 0.2, "grid.linewidth": 0.5,
    "figure.dpi": 150, "savefig.dpi": 200,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "legend.frameon": False, "lines.linewidth": 1.4,
})
MC = {"LR": "#0072B2", "HGB": "#009E73", "RF": "#D55E00", "KNN": "#CC79A7",
      "HGB2": "#E69F00"}
MG = ["#0072B2", "#D55E00", "#CC79A7", "#56B4E9", "#E69F00"]

LOG = []
MODELS = {"LR_lowcap": "LR", "RF_highcap": "RF", "KNN_memorize": "KNN"}
DIMS = {9: ("o", "-"), 64: ("s", "--"), 256: ("^", ":")}
NEUTRAL = "#555555"


def panel(ax, letter, title):
    ax.set_title(f"{letter}  {title}", loc="left", pad=9)


def legend_row(ax, handles, ncol=3):
    ax.axis("off")
    ax.legend(handles=handles, loc="center", ncol=ncol,
              columnspacing=1.3, handlelength=2.2)


def note_row(ax, text):
    ax.axis("off")
    ax.text(0, 0.5, text, transform=ax.transAxes, va="center", fontsize=9,
            color=NEUTRAL, linespacing=1.5)


def model_handles(models=("LR", "RF", "KNN")):
    return [plt.Line2D([], [], color=MC[m], lw=1.6, label=m) for m in models]


def dimension_handles():
    return [plt.Line2D([], [], color=NEUTRAL, marker=mk, ls=ls, ms=4,
                       label=f"d = {d}") for d, (mk, ls) in DIMS.items()]


def matched_curves(ax, data):
    # A line is one fixed target / tau / model / dimension, never a mixture of targets.
    assert data.clean_target.eq(0.15).all()
    assert data.tau_over_sigma.nunique() == 1
    for (mdl, dd), s in data.groupby(["model", "d"]):
        s = s.sort_values("leak_frac")
        assert not s.leak_frac.duplicated().any(), f"duplicate curve cells: {mdl}/{dd}"
        mk, ls = DIMS[int(dd)]
        ax.plot(100 * s.leak_frac, s.delta_points, color=MC[MODELS[mdl]],
                marker=mk, ls=ls, ms=4)
    ax.axhline(0, color=NEUTRAL, lw=0.7)
    ax.set_xlim(-3, 103)
    ax.set_xticks([0, 25, 50, 75, 100])


def rd(name, required=True):
    p = OUT / name
    if not p.exists():
        if required:
            raise SystemExit(f"MISSING artefact: {p}")
        return None
    return pd.read_csv(p)


def save(fig, name):
    for ext in ("pdf", "png"):
        p = FIG / f"{name}.{ext}"
        fig.savefig(p)
        assert p.exists() and p.stat().st_size > 1000, f"render failed: {p}"
        print(f"wrote {p} ({p.stat().st_size // 1024} KB)")
    plt.close(fig)
    LOG.append(name)


def claim(label, value):
    print(f"    [{label}] {value}")


# ---------------------------------------------------------------- Fig 1
def fig1():
    a1 = rd("A1_parse_coverage.csv")
    g2 = rd("G2_split_integrity.csv")
    pro = rd("EXP_protocol.csv")
    pl = pro[(pro["exp"] == "protocol") & (pro.grouping == "plant")].drop_duplicates("table")
    counts = pl.set_index("table").n_groups
    rows = a1.set_index("table").rows
    fig = plt.figure(figsize=(7, 5.3), layout="constrained")
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.15])
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    for ax in axes:
        ax.set_xlim(0, 100); ax.set_ylim(0, 10); ax.axis("off")

    def box(ax, x, w, text, color="#eef4f8"):
        ax.add_patch(FancyBboxPatch((x, 1.2), w, 6.6,
                     boxstyle="round,pad=0.25,rounding_size=0.4",
                     fc=color, ec=NEUTRAL, lw=0.8))
        ax.text(x + w / 2, 4.5, text, ha="center", va="center", linespacing=1.5)

    def arrow(ax, x1, x2):
        ax.add_patch(FancyArrowPatch((x1, 4.5), (x2, 4.5), arrowstyle="-|>",
                                     mutation_scale=12, lw=1, color=NEUTRAL))

    panel(axes[0], "A", "Metadata-only plant_id extraction")
    box(axes[0], 1, 29, f"Released table rows\nRaw {int(rows['raw']):,}\nCropped {int(rows['cropped']):,}")
    box(axes[0], 36, 28, "Parse filename fields\ncamera | rig | pot\nNo class or split input")
    box(axes[0], 70, 29, f"Distinct plant_id keys\nRaw {int(counts['raw']):,}\nCropped {int(counts['cropped']):,}")
    arrow(axes[0], 30, 36); arrow(axes[0], 64, 70)
    panel(axes[1], "B", "Separate comparison with the released class | rep key")
    box(axes[1], 1, 29, "Extracted plant_id\ncompared with\nreleased class | rep")
    box(axes[1], 36, 28, "Fragmentation\nOne plant_id\n→ several split keys", "#faeee6")
    box(axes[1], 70, 29, "Merging\nSeveral plant_id keys\n→ one split key", "#eef4f8")
    # Two routed branches from the comparison box, with clearance below all boxes.
    # Neither branch originates at fragmentation or implies fragmentation → merging.
    axes[1].set_ylim(-1.4, 10)
    for target, lane in [(50, 0.25), (84.5, -0.6)]:
        route = MplPath([(15.5, 0.95), (15.5, lane), (target, lane), (target, 0.95)])
        axes[1].add_patch(FancyArrowPatch(path=route, arrowstyle="-|>",
                                        mutation_scale=12, lw=1, color=NEUTRAL))
    panel(axes[2], "C", "Check split exposure and metric effects separately")
    box(axes[2], 1, 47, "Fragmentation can expose the same plant\nto train and test; quantify straddling\nand evaluate the paired metric contrast.", "#faeee6")
    box(axes[2], 52, 47, "Merging: fewer split groups;\nspecimen count unchanged.\nNo straddling alone does not fix the metric.")
    claim("Fig1", f"parse coverage {a1.parsed.iloc[0]}/{a1.rows.iloc[0]} rows "
                  f"(raw) ; (class,replicate) key pairs with conflicting label "
                  f"= {int(g2.pairs_with_conflicting_label.max())}")
    pro = rd("EXP_protocol.csv")
    pl = pro[(pro["exp"] == "protocol") & (pro.grouping == "plant")].drop_duplicates("table")
    claim("Fig1 keys", "distinct camera|rig|pot keys " + ", ".join(
        f"{r.table}={int(r.n_groups)}" for r in pl.itertuples())
        + f" ; distinct camera fields raw={int(a1.cameras.iloc[0])} "
        f"cropped={int(a1.cameras.iloc[1])} (one camera seen under two rig/pot combos "
        f"yields two keys)")
    save(fig, "fig1_pipeline")


# ---------------------------------------------------------------- Fig 2
def fig2():
    p = rd("EXP_protocol.csv")
    pc = rd("EXP_paired_ci.csv")
    pro = p[p["exp"] == "protocol"]
    assert len(pro) == 24, f"protocol rows {len(pro)} != 24"
    order = ["image", "plant", "rep_within", "rep_pooled"]
    fig = plt.figure(figsize=(7, 7.2), layout="constrained")
    gs = fig.add_gridspec(4, 2, height_ratios=[3.4, 2.1, 0.35, 0.5])
    for i, tb in enumerate(["raw", "cropped"]):
        ax = fig.add_subplot(gs[0, i])
        labels, ys = [], []
        y = 0
        for mdl in ["LR", "HGB", "RF"]:
            s = pc[(pc.table == tb) & (pc.model == mdl)].sort_values("seed")
            assert not s.seed.duplicated().any()
            for r in s.itertuples():
                ax.errorbar(r.delta_pts, y,
                            xerr=[[r.delta_pts - r.ci_lo_pts], [r.ci_hi_pts - r.delta_pts]],
                            fmt="o", ms=4, lw=1.1, color=MC[mdl], capsize=2)
                labels.append(f"{mdl} · s{int(r.seed)}"); ys.append(y)
                claim("Fig2 per-seed 95% CI", f"{tb}/{mdl}/seed={int(r.seed)}: "
                      f"{r.delta_pts:+.2f} [{r.ci_lo_pts:+.2f},{r.ci_hi_pts:+.2f}] pts")
                y += 1
            y += 0.6
        ax.set_yticks(ys, labels)
        ax.set_ylim(y - 0.3, -0.7)
        ax.set_xlim(-4, 86); ax.set_xticks([0, 20, 40, 60, 80])
        ax.axvline(0, color=NEUTRAL, lw=0.9)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Paired image − plant Δ (pts)")
        panel(ax, "AB"[i], f"{tb.capitalize()}: per-seed 95% CI")

        ax = fig.add_subplot(gs[1, i])
        sub = pro[pro.table == tb]
        for j, mdl in enumerate(["LR", "HGB", "RF"]):
            vals, sd = [], []
            for gp in order:
                r = sub[(sub.grouping == gp) & (sub.model == mdl)]
                assert len(r) == 1, f"{tb}/{gp}/{mdl} rows={len(r)}"
                vals.append(100 * float(r.macro_f1.iloc[0]))
                sd.append(100 * float(r.sd_f1.iloc[0]))
            ax.errorbar(np.arange(4) + (j - 1) * 0.18, vals, yerr=sd,
                        fmt="o", color=MC[mdl], ms=4, capsize=2, lw=1)
        ax.set_xticks(range(4), ["Image", "Plant", "Rep\nwithin", "Rep\npooled"])
        ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Macro-F1 (%)")
        panel(ax, "CD"[i], f"{tb.capitalize()}: CV mean ± SD")
    legend_row(fig.add_subplot(gs[2, :]), model_handles(("LR", "HGB", "RF")))
    note_row(fig.add_subplot(gs[3, :]),
             "A–B: matched evaluation frames; intervals are per seed, not a pooled CI.\n"
             "C–D: separate cross-validation endpoints; not the paired estimand above.")
    for tb in ["raw", "cropped"]:
        for mdl in ["LR", "HGB", "RF"]:
            s = pc[(pc.table == tb) & (pc.model == mdl)]
            excl = int((s.ci_lo_pts > 0).sum())
            claim("Fig2 CI", f"{tb}/{mdl}: mean {s.delta_pts.mean():+.1f} pts "
                             f"[{s.ci_lo_pts.min():.1f},{s.ci_hi_pts.max():.1f}] "
                             f"mean-of-bounds [{s.ci_lo_pts.mean():.1f},"
                             f"{s.ci_hi_pts.mean():.1f}] "
                             f"{excl}/{len(s)} seeds exclude 0")
    for (tb, mdl), g in pro.groupby(["table", "model"]):
        d = 100 * (g[g.grouping == "image"].macro_f1.iloc[0] - g[g.grouping == "plant"].macro_f1.iloc[0])
        claim("Fig2 bars", f"{tb}/{mdl} image-plant = {d:+.1f} pts")
    save(fig, "fig2_grouping_conventions")


# ---------------------------------------------------------------- Fig 3
def fig3():
    lad = rd("EXP_leakage_ladder.csv")
    raw = rd("SIM_inflation_grid.csv")
    m = rd("SIM_matched_grid.csv")
    fv = rd("FINAL_sim_vs_measured.csv")
    fig = plt.figure(figsize=(7, 7.4), layout="constrained")
    gs = fig.add_gridspec(6, 2, height_ratios=[3, 0.35, 0.35, 2.6, 0.4, 0.8])
    ax = fig.add_subplot(gs[0, 0])
    lam = lad.groupby(["table", "model", "leak_frac"], as_index=False).macro_f1.mean()
    for (tb, mdl), s in lam.groupby(["table", "model"]):
        if mdl not in ("LR", "RF"):
            continue
        s = s.sort_values("leak_frac")
        assert not s.leak_frac.duplicated().any()
        base = float(s.loc[s.leak_frac.eq(0), "macro_f1"].iloc[0])
        ax.plot(100 * s.leak_frac, 100 * (s.macro_f1 - base), marker="o", ms=4,
                ls="-" if tb == "raw" else "--", color=MC[mdl])
        claim("Fig3 stress endpoint", f"{tb}/{mdl}: "
              f"{100 * (s.loc[s.leak_frac.eq(1), 'macro_f1'].iloc[0] - base):+.2f} pts")
    ax.set_xlabel("Evaluated plants added to train (%)")
    ax.set_ylabel("Macro-F1 change (pts)")
    ax.set_xlim(-3, 103); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-5, 100)
    panel(ax, "A", "Released-table\nresubstitution stress")

    ax = fig.add_subplot(gs[0, 1])
    sub = m[m.clean_target.eq(0.15) & m.tau_over_sigma.eq(1)]
    matched_curves(ax, sub)
    ax.set_xlabel("Simulated identity leakage (%)")
    ax.set_ylabel("Macro-F1 change (pts)")
    ax.set_ylim(-5, 100)
    panel(ax, "B", "Simulation: target 0.15, τ/σ = 1")
    tb_handles = [plt.Line2D([], [], color=NEUTRAL, ls=ls, label=tb)
                  for tb, ls in [("Raw", "-"), ("Cropped", "--")]]
    legend_row(fig.add_subplot(gs[1, :]), model_handles() + tb_handles, ncol=5)
    legend_row(fig.add_subplot(gs[2, :]), dimension_handles())

    ax = fig.add_subplot(gs[3, 0])
    c0 = raw[raw.leak_frac.eq(0)]
    dims = sorted(c0.d.unique())
    for i, dd in enumerate(dims):
        s = c0[c0.d.eq(dd)]
        ax.scatter(np.linspace(i - 0.18, i + 0.18, len(s)), 100 * s.macro_f1,
                   s=18, color=NEUTRAL)
        sat = int(s.macro_f1.ge(0.99).sum())
        ax.text(i, 109, f"{sat}/{len(s)} ≥99%", ha="center", fontsize=8)
    ax.axhline(99, color=NEUTRAL, ls=":", lw=0.8)
    ax.set_xticks(range(len(dims)), [f"d = {int(d)}" for d in dims])
    ax.set_ylim(0, 118); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("No-leak macro-F1 (%)")
    panel(ax, "C", "Uncalibrated grid: ceiling cells")
    claim("Fig3 ceiling", f"{c0.macro_f1.ge(.99).sum()}/{len(c0)} clean cells ≥99%")

    ax = fig.add_subplot(gs[3, 1])
    comp = fv[fv.model.isin(["LR", "RF"])].sort_values(["table", "model"])
    for y, r in enumerate(comp.itertuples()):
        ax.errorbar(r.measured_pooled_minus_within_pts, y - 0.13,
                    xerr=r.measured_sd_pts, fmt="o", color=NEUTRAL, ms=4, capsize=2)
        ax.plot([r.pred_min_pts, r.pred_max_pts], [y + 0.13] * 2, color=MC[r.model], lw=2)
        ax.scatter(r.pred_matched_d9_pts, y + 0.13, marker="s", color=MC[r.model], s=18)
        claim("Fig3 comparison", f"{r.table}/{r.model}: pooled−within "
              f"{r.measured_pooled_minus_within_pts:+.2f} ± {r.measured_sd_pts:.2f} SD; "
              f"simulation range [{r.pred_min_pts:+.2f}, {r.pred_max_pts:+.2f}], "
              f"cells={r.pred_cells}, calibrated={r.calibrated}")
    ax.set_yticks(range(len(comp)), [f"{r.table} {r.model}" for r in comp.itertuples()])
    ax.invert_yaxis(); ax.axvline(0, color=NEUTRAL, lw=0.7)
    ax.set_xlabel("Pooled − within / simulated Δ (pts)")
    panel(ax, "D", "Key fragmentation vs CV:\nnot validation")
    legend_row(fig.add_subplot(gs[4, :]), [
        plt.Line2D([], [], color=NEUTRAL, marker="o", ls="none", label="Measured mean ± SD"),
        plt.Line2D([], [], color=NEUTRAL, marker="s", label="Simulated cell / grid range")], ncol=2)
    note_row(fig.add_subplot(gs[5, :]),
             "A adds evaluated frames to training: resubstitution stress, not independent testing.\n"
             "B targets clean F1 = 0.15; achieved calibration varies; absent cells are not imputed.\n"
             "D uses key fragmentation, not copy injection: grid ranges are not confidence intervals.")
    save(fig, "fig3_measured_vs_simulated")


# ---------------------------------------------------------------- Fig 4
def fig4():
    g = rd("SIM_keyintegrity_groups.csv")
    k = rd("SIM_keyintegrity.csv")
    i1c = rd("I1_plant_to_replicate_cropped.csv")
    i1r = rd("I1_plant_to_replicate_raw.csv")
    i2c = rd("I2_replicate_to_plant_cropped.csv")
    fig = plt.figure(figsize=(7, 7.3), layout="constrained")
    gs = fig.add_gridspec(6, 2, height_ratios=[2.5, 0.4, 2.5, 0.35, 0.35, 0.8])
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1])
    # Use one explicit structural cell, not column-wise maxima from different cells.
    structural = g[g.d.eq(9) & g.tau_over_sigma.eq(2) & g.model.eq("RF_highcap")]
    assert len(structural) and structural.plants.eq(422).all()
    for mode, color in [("fragment", MC["RF"]), ("merge", MC["LR"])]:
        s = structural[structural["mode"].eq(mode)].sort_values("key_error_rate")
        assert not s.key_error_rate.duplicated().any()
        a.plot(100 * s.key_error_rate, s.n_keys, "-o", ms=4, color=color)
        b.plot(100 * s.key_error_rate, s.any_fold_leaking_plant_pct, "-o", ms=4, color=color)
        b.plot(100 * s.key_error_rate, s.any_fold_leaking_row_pct, "--s", ms=4, color=color)
        end = s.iloc[-1]
        claim("Fig4 structural", f"{mode}, d=9, τ/σ=2, RF: {end.n_keys} keys, "
              f"{end.plants} plants; any-fold exposure {end.any_fold_leaking_plant_pct}% plants / "
              f"{end.any_fold_leaking_row_pct}% rows; worst-fold {end.leaking_plant_pct}% plants / "
              f"{end.leaking_row_pct}% rows at q={end.key_error_rate}")
    a.axhline(422, color=NEUTRAL, ls=":", lw=1.2)
    a.set_ylabel("Grouping keys / true plants")
    a.set_ylim(150, 900)
    b.set_ylabel("Straddling plants / exposed rows (%)")
    b.set_ylim(-2, 100)
    for ax in (a, b):
        ax.set_xlim(-3, 103); ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Grouping-key error rate (%)")
    panel(a, "A", "Grouping keys\nTrue plants = 422")
    panel(b, "B", "Any-fold exposure: d = 9, τ/σ = 2")
    legend_row(fig.add_subplot(gs[1, :]), [
        plt.Line2D([], [], color=MC["RF"], label="Fragmentation"),
        plt.Line2D([], [], color=MC["LR"], label="Merging"),
        plt.Line2D([], [], color=NEUTRAL, ls=":", label="422 true plants"),
        plt.Line2D([], [], color=NEUTRAL, marker="o", label="Plants (B)"),
        plt.Line2D([], [], color=NEUTRAL, marker="s", ls="--", label="Rows (B)")], ncol=3)
    for j, mode in enumerate(["fragment", "merge"]):
        ax = fig.add_subplot(gs[2, j])
        sub = k[k["mode"].eq(mode) & k.tau_over_sigma.eq(2)]
        for (mdl, dd), s in sub.groupby(["model", "d"]):
            s = s.sort_values("key_error_rate")
            assert not s.key_error_rate.duplicated().any()
            mk, ls = DIMS[int(dd)]
            ax.plot(100 * s.key_error_rate, s.delta_vs_clean_points,
                    color=MC[MODELS[mdl]], marker=mk, ls=ls, ms=4)
        ax.axhline(0, color=NEUTRAL, lw=0.8)
        ax.set_xlim(-3, 103); ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim((-5, 75) if mode == "fragment" else (-3, 3))
        ax.set_xlabel("Grouping-key error rate (%)")
        ax.set_ylabel("Macro-F1 change (pts)")
        panel(ax, "CD"[j], f"{'Fragmentation' if j == 0 else 'Merging'} metric: τ/σ = 2")
        claim("Fig4 metric", f"{mode}: range {sub.delta_vs_clean_points.min():+.2f} "
              f"to {sub.delta_vs_clean_points.max():+.2f} pts; fixed τ/σ=2")
    legend_row(fig.add_subplot(gs[3, :]), model_handles())
    legend_row(fig.add_subplot(gs[4, :]), dimension_handles())
    fr = [int(i1r.n_rep.gt(1).sum()), int(i1c.n_rep.gt(1).sum()), int(i2c.n_plant.gt(1).sum())]
    tt = [len(i1r), len(i1c), len(i2c)]
    note_row(fig.add_subplot(gs[5, :]),
             "B: mean exposure across any of five folds over three seeds; not worst single-fold exposure.\n"
             "Merging reduces grouping keys, not specimens; zero exposure is plotted at zero.\n"
             f"Within-library census: fragmentation raw {fr[0]}/{tt[0]}, cropped {fr[1]}/{tt[1]};\n"
             f"cropped merged keys {fr[2]}/{tt[2]}. These counts are separate from simulations.")
    claim("Fig4 real", f"fragmented raw {fr[0]}/{tt[0]}, cropped {fr[1]}/{tt[1]}; merged {fr[2]}/{tt[2]}")
    save(fig, "fig4_fragment_vs_merge")


# ---------------------------------------------------------------- Fig 5
def fig5():
    c = rd("DIAG_detector_census.csv")
    roc = rd("DIAG_dup_detector_roc.csv")
    det = rd("SIM_detectability.csv")
    fig = plt.figure(figsize=(7, 7.7), layout="constrained")
    gs = fig.add_gridspec(6, 2, height_ratios=[2.6, 0.4, 2.8, 0.35, 0.35, 0.8])
    ax = fig.add_subplot(gs[0, 0])
    sub = c[c.table.eq("cropped") & c.split.eq("NEW8split") & c.leaking_plants_gt.eq(13)]
    assert len(sub) == 4 and sub.plant_recall_pct.notna().all()
    names = {"D1_exact_feature_vector": "Exact\nfeatures", "D2_dup_dataset_filename": "Dataset +\nfilename",
             "D3_dup_filename_any_dataset": "Filename\n(any dataset)",
             "D4_dup_class_replicate_key": "Class +\nreplicate"}
    y = np.arange(len(sub))
    ax.barh(y, sub.plant_recall_pct, height=0.6, color=MC["LR"])
    ax.set_yticks(y, [names[r.detector] for r in sub.itertuples()], fontsize=8)
    ax.invert_yaxis(); ax.set_xlim(0, 126); ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Plant recall (%)")
    for yy, r in zip(y, sub.itertuples()):
        ax.text(r.plant_recall_pct + 2, yy, f"{r.plant_recall_pct:.0f}%", va="center", fontsize=8)
        claim("Fig5 census", f"cropped/NEW8split/{r.detector}: recall={r.plant_recall_pct}%, "
              f"false flags={r.false_flag_plants}, GT={r.leaking_plants_gt}")
    panel(ax, "A", "Real census: cropped NEW8\nGT = 13 plants")

    ax = fig.add_subplot(gs[0, 1])
    keep = roc[roc.table.eq("cropped") & roc.split.eq("NEW8split") & roc.leaking_plants_gt.eq(13)]
    assert keep.recall_pct.notna().all()
    for exact, marker, color in [(False, "o", MC["RF"]), (True, "s", MC["LR"])]:
        s = keep[keep.eps.eq(0) == exact]
        ax.scatter(s.recall_pct, s.precision_pct, marker=marker, color=color,
                   s=36, alpha=0.8)
    ax.set_xlim(0, 110); ax.set_ylim(0, 110)
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Plant recall (%)"); ax.set_ylabel("Plant precision (%)")
    panel(ax, "B", "Real precision–recall\nThreshold points (GT = 13)")
    legend_row(fig.add_subplot(gs[1, :]), [
        plt.Line2D([], [], color=MC["LR"], marker="s", ls="none", label="ε = 0 (exact)"),
        plt.Line2D([], [], color=MC["RF"], marker="o", ls="none", label="ε > 0 (tolerance)")], ncol=2)

    # Old synthetic artefacts encoded GT=0 recall as 0; exclude it, never define 0/0.
    valid = det[det.model.eq("RF_highcap") & det.tau_over_sigma.eq(1) & det.leaking_plants.gt(0)]
    for j, mode in enumerate(["copy", "distinct"]):
        ax = fig.add_subplot(gs[2, j])
        for dd, s in valid[valid["mode"].eq(mode)].groupby("d"):
            s = s.sort_values("key_error_rate")
            assert not s.key_error_rate.duplicated().any()
            color = {9: MC["LR"], 64: MC["RF"]}[int(dd)]
            for col, mk, ls in [("dedup_exact_recall_pct", "s", "--"),
                                ("dedup_tolerance_recall_pct", "o", "-")]:
                shown = s.dropna(subset=[col])
                ax.plot(100 * shown.key_error_rate, shown[col], marker=mk, ls=ls, ms=4, color=color)
                claim("Fig5 synthetic", f"{mode}/d={dd}/τ/σ=1/{col}: "
                      f"{shown[col].min():.1f}–{shown[col].max():.1f}% (GT>0 only)")
        ax.set_xlim(0, 103); ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(-5, 108); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Simulated key-error rate (%)")
        ax.set_ylabel("Duplicate-rule recall (%)")
        panel(ax, "CD"[j], f"Synthetic: {'copied' if mode == 'copy' else 'distinct'} frames")
    legend_row(fig.add_subplot(gs[3, :]), [
        plt.Line2D([], [], color=MC["LR"], label="d = 9"),
        plt.Line2D([], [], color=MC["RF"], label="d = 64")], ncol=2)
    legend_row(fig.add_subplot(gs[4, :]), [
        plt.Line2D([], [], color=NEUTRAL, marker="s", ls="--", label="Exact"),
        plt.Line2D([], [], color=NEUTRAL, marker="o", label="Tolerance")], ncol=2)
    note_row(fig.add_subplot(gs[5, :]),
             "A–B use only the verified 13-plant leak; all four A detectors have zero false flags.\n"
             "B: overlapping threshold points are not connected; tolerance precision is only 5–7%.\n"
             "C–D: RF detector artefacts, τ/σ = 1; GT = 0 recall is undefined and omitted.")
    save(fig, "fig5_detectors")


# ---------------------------------------------------------------- Fig 6
def fig6():
    m = rd("SIM_matched_grid.csv")
    fixed = m[m.clean_target.eq(0.15)]
    fig = plt.figure(figsize=(7, 9), layout="constrained")
    gs = fig.add_gridspec(6, 1, height_ratios=[2.5, 2.5, 2.5, 0.3, 0.3, 0.6])
    for i, tau in enumerate([0.3, 1.0, 2.0]):
        ax = fig.add_subplot(gs[i])
        sub = fixed[fixed.tau_over_sigma.eq(tau)]
        assert len(sub)
        matched_curves(ax, sub)  # Asserts unique leak_frac in each model/d curve.
        ax.set_ylim(-5, 100); ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Macro-F1 change (pts)")
        if i == 2:
            ax.set_xlabel("Simulated identity leakage (%)")
        panel(ax, "ABC"[i], f"τ/σ = {tau:g}; clean target = 0.15")
        for (mdl, dd), s in sub.groupby(["model", "d"]):
            claim("Fig6 curve", f"τ/σ={tau:g}/{mdl}/d={dd}: {len(s)} unique leak fractions, "
                  f"full-leak Δ={s.loc[s.leak_frac.eq(1), 'delta_points'].iloc[0]:+.2f} pts")
    legend_row(fig.add_subplot(gs[3]), model_handles())
    legend_row(fig.add_subplot(gs[4]), dimension_handles())
    note_row(fig.add_subplot(gs[5]),
             "Each line fixes model, dimension, τ/σ and clean target; missing settings are absent.\n"
             "Calibration targets are approximate. This simulation is not the released-table stress test.\n"
             "Grid settings are sensitivity analyses, not independent replicates for a sign-flip test.")
    save(fig, "fig6_capacity_dependence")


# ---------------------------------------------------------------- Fig 7
def fig7():
    c = pd.concat([rd("SIM_coverage.csv"), rd("SIM_coverage_knn.csv")], ignore_index=True)
    fp = rd("FINAL_precision.csv")
    ci = rd("EXP_confidence_intervals.csv")
    ks = [25, 50, 125, 250, 500]
    assert sorted(c.k_plants.unique()) == ks
    assert not c.duplicated(["model", "scheme", "k_plants"]).any()
    assert c.n_classes_sampled.eq(25).all() and (c.k_per_class * 25).eq(c.k_plants).all()
    fig = plt.figure(figsize=(7, 7.6), layout="constrained")
    gs = fig.add_gridspec(6, 2, height_ratios=[2.8, 0.35, 0.35, 2, 0.4, 1.15])
    a = fig.add_subplot(gs[0, 0]); b = fig.add_subplot(gs[0, 1])
    estimates = []
    for (mdl, scheme), s in c.groupby(["model", "scheme"]):
        s = s.sort_values("k_plants")
        assert s.k_plants.tolist() == ks
        color = MC[MODELS[mdl]]
        ls, mk = ("--", "x") if scheme == "iid" else ("-", "o")
        a.plot(s.k_plants, s.coverage_pct, ls=ls, marker=mk, color=color, ms=4)
        # Linear width axis includes the actual zero-width cluster intervals.
        b.plot(s.k_plants, 100 * s.mean_ci_width, ls=ls, marker=mk, color=color, ms=4)
        positive = s[s.mean_ci_width.gt(0)]
        assert len(positive) >= 2
        exponent, log_a = np.polyfit(np.log(positive.k_plants), np.log(positive.mean_ci_width), 1)
        assert exponent < 0
        k_est = float(np.exp((np.log(0.04) - log_a) / exponent))
        final = fp[fp.model.eq(mdl) & fp.scheme.eq(scheme)]
        assert len(final) == 1
        assert abs(k_est - final.plants_for_pm2pts.iloc[0]) < 2, "stale precision artefact"
        estimates.append((mdl, scheme, k_est))
        claim("Fig7 observed", f"{mdl}/{scheme}: coverage {s.coverage_pct.tolist()}%; "
              f"widths {s.mean_ci_width.tolist()}; zero widths={s.mean_ci_width.eq(0).sum()}")
        claim("Fig7 fit", f"{mdl}/{scheme}: positive-width n={len(positive)}, exponent={exponent:.3f}, "
              f"width=4 pts crossing k≈{k_est:.1f}, extrapolated={k_est > max(ks)}")
    for ax in (a, b):
        ax.set_xscale("log"); ax.set_xticks(ks, [str(k) for k in ks], fontsize=8)
        ax.minorticks_off(); ax.set_xlabel("Test plants (log scale)")
        ax.set_xlim(22, 560)
    a.axhline(95, color=NEUTRAL, ls=":", lw=1)
    a.set_ylim(-4, 104); a.set_yticks([0, 25, 50, 75, 95])
    a.set_ylabel("Empirical 95% CI coverage (%)")
    b.axhline(4, color=NEUTRAL, ls=":", lw=1)
    b.set_ylim(-0.3, 10); b.set_ylabel("Mean CI full width (pts)")
    panel(a, "A", "Coverage: not uniformly nominal")
    panel(b, "B", "Observed widths, including zero")
    legend_row(fig.add_subplot(gs[1, :]), model_handles())
    legend_row(fig.add_subplot(gs[2, :]), [
        plt.Line2D([], [], color=NEUTRAL, marker="x", ls="--", label="Frame iid"),
        plt.Line2D([], [], color=NEUTRAL, marker="o", label="Plant cluster"),
        plt.Line2D([], [], color=NEUTRAL, ls=":", label="95% (A) / 4 pts (B)")])

    ax = fig.add_subplot(gs[3, :])
    ax.axvspan(25, 500, color="#eeeeee", zorder=0)
    ax.axvline(500, color=NEUTRAL, lw=0.9, ls=":")
    for mdl, scheme, k_est in estimates:
        y = ["LR_lowcap", "RF_highcap", "KNN_memorize"].index(mdl)
        y += -0.16 if scheme == "iid" else 0.16
        marker = "s" if scheme == "iid" else "o"
        ax.scatter(k_est, y, marker=marker, s=45, edgecolors=MC[MODELS[mdl]],
                   facecolors="none" if k_est > 500 else MC[MODELS[mdl]])
        ax.text(k_est + 14, y, f"{k_est:.0f}" + (" extrap." if k_est > 500 else ""),
                va="center", fontsize=8)
    ax.set_yticks(range(3), ["LR", "RF", "KNN"])
    ax.set_ylim(2.6, -0.6); ax.set_xlim(0, 880)
    ax.set_xticks([0, 100, 250, 500, 750])
    ax.set_xlabel("Test-plant count at fitted full width = 4 pts (±2 pts)")
    panel(ax, "C", "Positive-width trend estimates, not sample-size requirements")
    legend_row(fig.add_subplot(gs[4, :]), [
        plt.Line2D([], [], color=NEUTRAL, marker="s", ls="none", label="Iid fit"),
        plt.Line2D([], [], color=NEUTRAL, marker="o", ls="none", label="Cluster fit"),
        plt.Line2D([], [], color=NEUTRAL, marker="o", mfc="none", ls="none", label="Beyond k = 500")])
    real_notes = []
    for tb in ["raw", "cropped"]:
        s = ci[ci.table.eq(tb)].set_index("scheme")
        iid = s.loc["iid_image_bootstrap"]; cluster = s.loc["plant_cluster_bootstrap"]
        real_notes.append(f"{tb.capitalize()}: {int(cluster.n_units)} plants / {int(iid.n_units):,} frames; "
                          f"CI widths {100 * cluster.ci_width:.2f} / {100 * iid.ci_width:.2f} pts.")
        claim("Fig7 real", real_notes[-1])
    note_row(fig.add_subplot(gs[5, :]),
             "k = 25: one plant/class; cluster resampling degenerates (width = 0, coverage = 0%).\n"
             "C fits only positive widths; shaded range is sampled. Width alone does not validate coverage.\n"
             "These model-specific simulation trends are not universal requirements for the real data.\n"
             + "\n".join(real_notes))
    save(fig, "fig7_coverage_precision")


# ---------------------------------------------------------------- Fig 8
def fig8():
    e = rd("E1_class_retention.csv").sort_values("raw_rows", ascending=False).reset_index(drop=True)
    i1 = rd("I1_plant_to_replicate_cropped.csv")
    d2 = set(i1.loc[i1.dataset.eq("accessions_dataset2"), "classes"].astype(str))
    fig = plt.figure(figsize=(7, 8), layout="constrained")
    gs = fig.add_gridspec(4, 2, height_ratios=[8, 0.4, 0.4, 1.1])
    ax = fig.add_subplot(gs[0, 0])
    ys = np.arange(len(e))
    ax.barh(ys - 0.18, e.raw_rows, height=0.34,
            color=[MC["RF"] if v else MC["LR"] for v in e.dropped_in_cropped])
    ax.barh(ys + 0.18, e.crop_rows.fillna(0), height=0.34, color=NEUTRAL)
    ax.set_yticks(ys, e["class"], fontsize=8)
    ax.set_ylim(len(e) - 0.4, -0.6)
    ax.set_xlabel("Released-table rows")
    ax.set_xticks([0, 2000, 4000]); ax.grid(axis="y", visible=False)
    panel(ax, "A", f"All {len(e)} ecotypes: raw / cropped")

    keep = e[~e.dropped_in_cropped].copy().sort_values("crop_rows", ascending=False)
    keep["in_ds2"] = keep["class"].isin(d2)
    ax = fig.add_subplot(gs[0, 1])
    ys = np.arange(len(keep))
    ax.barh(ys, keep.crop_rows, height=0.65,
            color=[MC["RF"] if v else "#999999" for v in keep.in_ds2])
    ax.set_yticks(ys, keep["class"], fontsize=8)
    ax.set_ylim(len(keep) - 0.4, -0.6)
    ax.set_xlabel("Cropped rows (linear scale)")
    ax.set_xticks([0, 1000, 2000]); ax.grid(axis="y", visible=False)
    panel(ax, "B", f"{len(keep)} retained ecotypes")
    legend_row(fig.add_subplot(gs[1, :]), [
        plt.Rectangle((0, 0), 1, 1, color=MC["LR"], label="Raw: retained"),
        plt.Rectangle((0, 0), 1, 1, color=MC["RF"], label="Raw: dropped"),
        plt.Rectangle((0, 0), 1, 1, color=NEUTRAL, label="Cropped (A)")])
    legend_row(fig.add_subplot(gs[2, :]), [
        plt.Rectangle((0, 0), 1, 1, color=MC["RF"], label="Dataset-2 ecotype (B)"),
        plt.Rectangle((0, 0), 1, 1, color="#999999", label="Other retained ecotype (B)")], ncol=2)
    total = keep.crop_rows.sum(); big = keep.loc[keep.in_ds2, "crop_rows"].sum()
    dropped = int(e.dropped_in_cropped.sum())
    lost_rows = int(e.loc[e.dropped_in_cropped, "raw_rows"].sum())
    note_row(fig.add_subplot(gs[3, :]),
             f"{dropped} ecotypes absent from cropped table: {lost_rows:,} raw-table rows.\n"
             f"The {len(d2)} dataset-2 ecotypes contribute {big:,.0f}/{total:,.0f} cropped rows "
             f"({100 * big / total:.1f}%).\n"
             f"Largest/smallest retained class = {keep.crop_rows.max() / keep.crop_rows.min():.1f}×.\n"
             "Row retention describes the release; it does not measure segmentation performance.")
    claim("Fig8", f"dropped {dropped} ecotypes, {lost_rows} raw rows; dataset-2 ecotype share "
          f"{100 * big / total:.1f}% ({big:.0f}/{total:.0f})")
    f2 = rd("F2_replicate_series.csv")
    per = f2[f2.table.eq("cropped")].groupby(["dataset", "class"]).rows.sum().reset_index()
    ds1 = per[per.dataset.eq("accessions_dataset1") & per["class"].isin(d2)]
    ds2 = per[per.dataset.eq("accessions_dataset2") & per["class"].isin(d2)]
    assert len(ds1) == len(d2) == len(ds2) == 8
    claim("Fig8 imbalance", f"same 8 ecotypes: dataset1 {int(ds1.rows.sum())} rows vs "
          f"dataset2 {int(ds2.rows.sum())} rows")
    save(fig, "fig8_class_retention")


# ---------------------------------------------------------------- Fig 9
def fig9():
    d = rd("EXP_drift_class_size_control.csv")
    assert set(d.scenario) == {"class_and_size_matched"}
    fig = plt.figure(figsize=(7, 4.6), layout="constrained")
    gs = fig.add_gridspec(4, 2, height_ratios=[2.4, 1, 0.6, 0.7])
    plotted = []
    for i, mdl in enumerate(["RF", "LR"]):
        ax = fig.add_subplot(gs[0, i])
        sub = d[d.table.eq("cropped") & d.model.eq(mdl)]
        random = sub[sub.condition.eq("drop_random_class_size_matched")]
        removed = sub[sub.condition.eq("drop_shared_identity")]
        all_plants = sub[sub.condition.eq("all_plants")]
        assert len(removed) == len(all_plants) == 1 and len(random) == 200
        for col in ("n_train_plants", "n_test_plants", "n_classes"):
            assert random[col].eq(removed[col].iloc[0]).all(), (mdl, col)
        rnd = 100 * random.macro_f1
        identity = 100 * float(removed.macro_f1.iloc[0])
        baseline = 100 * float(all_plants.macro_f1.iloc[0])
        counts, _, _ = ax.hist(rnd, bins=np.arange(0, 102, 2), color="#bbbbbb",
                               edgecolor="#888888", lw=0.5)
        ax.axvline(identity, color=MC[mdl], lw=1.7)
        ax.axvline(baseline, color=NEUTRAL, ls="--", lw=1.2)
        ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Macro-F1 (%)")
        ax.set_ylabel("Random controls (count)")
        panel(ax, "AB"[i], f"{mdl}: class + plant-count matched")
        plotted.append((ax, float(counts.max())))
        below = int(rnd.le(identity).sum())
        note_row(fig.add_subplot(gs[1, i]),
                 f"All {baseline:.1f} → shared-ID removal {identity:.1f}%\n"
                 f"Random median {rnd.median():.1f}%\n"
                 f"Central 95%: {rnd.quantile(.025):.1f}–{rnd.quantile(.975):.1f}%\n"
                 f"Random ≤ shared-ID score: {below}/{len(rnd)}")
        claim("Fig9 strict control", f"cropped/{mdl}: all={baseline:.2f}, "
              f"shared-ID={identity:.2f}, random median={rnd.median():.2f}, "
              f"central95%=[{rnd.quantile(.025):.2f},{rnd.quantile(.975):.2f}], "
              f"random≤shared-ID={below}/{len(rnd)}; "
              f"train/test plants={int(removed.n_train_plants.iloc[0])}/"
              f"{int(removed.n_test_plants.iloc[0])}, classes={int(removed.n_classes.iloc[0])}")
    ymax = max(n for _, n in plotted) * 1.12
    for ax, _ in plotted:
        ax.set_ylim(0, ymax)
    legend_row(fig.add_subplot(gs[2, :]), [
        plt.Rectangle((0, 0), 1, 1, color="#bbbbbb", label="Class + plant-count matched random (n = 200)"),
        plt.Line2D([], [], color=NEUTRAL, ls="--", label="All plants (same six classes)"),
        plt.Line2D([], [], color=MC["RF"], label="RF shared-ID removal"),
        plt.Line2D([], [], color=MC["LR"], label="LR shared-ID removal")], ncol=2)
    note_row(fig.add_subplot(gs[3, :]),
             "Controls retain exactly 141 training / 11 test plants across the same six classes.\n"
             "Plant counts are matched within each class and library; frame counts are not matched.\n"
             "The finite-control rank does not isolate identity from all composition or domain effects.")
    save(fig, "fig9_identity_residue")


# ---------------------------------------------------------------- Fig 10
def fig10():
    c = rd("EXT_chronoroot_census.csv")
    col = rd("EXT_chronoroot_collisions.csv")
    tx = rd("EXT_chronoroot_taxonomy.csv")
    assert len(c) == 1
    r = c.iloc[0]
    order = ["named", "camN", "numeric+label", "numeric"]
    units = [int(tx.sub_kind.eq(k).sum()) for k in order]
    straddling = [int(tx.loc[tx.sub_kind.eq(k), "straddling"].sum()) for k in order]
    assert sum(units) == len(tx) == int(r.group_folders)
    assert sum(straddling) == len(col) == int(r.groups_straddling_folds)
    assert int(tx.n_images.sum()) == int(r.images) and int(tx.mixed_sub_kind.sum()) == 0
    assert int(tx.n_cases.sum()) == int(r.cases)
    fig = plt.figure(figsize=(7, 7.4), layout="constrained")
    gs = fig.add_gridspec(5, 2, height_ratios=[2.7, 0.4, 2.5, 0.6, 1])
    ax = fig.add_subplot(gs[0, 0])
    ys = np.arange(4)
    ax.barh(ys, straddling, height=0.6, color=MC["RF"])
    ax.barh(ys, np.array(units) - straddling, left=straddling, height=0.6, color="#cccccc")
    for y, s, u in zip(ys, straddling, units):
        ax.text(u + 0.8, y, f"{s}/{u}", va="center", fontsize=9)
    ax.set_yticks(ys, ["Named", "Camera (camN)", "Number + label", "Number"], fontsize=8)
    ax.invert_yaxis(); ax.set_xlim(0, 45)
    ax.set_xlabel("Acquisition units (category × folder)")
    panel(ax, "A", "Subfolder-name taxonomy")

    ax = fig.add_subplot(gs[0, 1])
    counts = [int(r.train_cases), int(r.val_cases), int(r.test_cases)]
    assert sum(counts) == int(r.cases)
    ax.bar(range(3), counts, width=0.6, color=["#999999", MC["HGB"], MC["RF"]])
    for x, n in enumerate(counts):
        ax.text(x, n + 3, str(n), ha="center", fontsize=9)
    ax.set_xticks(range(3), ["Train", "Validation", "Test"])
    ax.set_ylabel("Cases (count)"); ax.set_ylim(0, 140)
    panel(ax, "B", "Official-rule replay\nTrain / validation / test counts")
    legend_row(fig.add_subplot(gs[1, :]), [
        plt.Rectangle((0, 0), 1, 1, color=MC["RF"], label="Straddles folds (A)"),
        plt.Rectangle((0, 0), 1, 1, color="#cccccc", label="One fold (A)")], ncol=2)

    ax = fig.add_subplot(gs[2, 0])
    sides = ["train|val", "test|train", "test|train|val"]
    assert col.sides.isin(sides).all()
    n_folders = [int(col.sides.eq(s).sum()) for s in sides]
    ax.bar(range(3), n_folders, width=0.6, color=MC["LR"])
    for x, n in enumerate(n_folders):
        ax.text(x, n + 0.4, str(n), ha="center", fontsize=9)
    ax.set_xticks(range(3), ["Train +\nvalidation", "Train +\ntest", "All three\nfolds"], fontsize=8)
    ax.set_ylabel("Acquisition units (count)"); ax.set_ylim(0, max(n_folders) * 1.25)
    panel(ax, "C", "Shared acquisition across folds")
    cc = col.cases.str.count(r"\+") + 1
    assert int(cc.sum()) == int(r.cases_on_straddling_groups)

    ax = fig.add_subplot(gs[2, 1])
    vals = [int(r.duplicate_image_keys), int(r.duplicates_across_group_folders)]
    ax.bar(range(2), vals, width=0.55, color=NEUTRAL)
    for x, n in enumerate(vals):
        ax.text(x, n + 0.05, str(n), ha="center", fontsize=9)
    ax.set_xticks(range(2), ["Duplicate\nimage keys", "Matching keys\nacross folders"], fontsize=8)
    ax.set_ylim(0, max(1, max(vals) * 1.3)); ax.set_yticks([0, 1] if max(vals) == 0 else ax.get_yticks())
    ax.set_ylabel("Filename + file-size matches (count)")
    panel(ax, "D", "Filename-size matching\nNot content hashes")
    note_row(fig.add_subplot(gs[3, :]),
             f"{int(r.groups_straddling_folds)}/{int(r.group_folders)} acquisition units straddle "
             f"({r.group_straddle_pct:.1f}%); {int(r.cases_on_straddling_groups)}/{int(r.cases)} cases "
             f"lie in them ({r.case_pct_on_straddling_groups:.1f}%).\n"
             f"Replay: {counts[0]}/{counts[1]}/{counts[2]} train/validation/test; "
             f"{int(r.images)} images; {tx.folder.nunique()} distinct folder names.")
    note_row(fig.add_subplot(gs[4, :]),
             "A: labels describe naming schemes; ratios show straddling units / category totals.\n"
             "Named MultipleVids units are forced to train; other cases are shuffled by the rule.\n"
             "Folders mark shared acquisition context, not universal biological plant identity.\n"
             "D uses filename + file size, not content hashes; zeros do not prove content uniqueness.\n"
             "This is a split audit: no segmentation-performance inflation was measured.")
    claim("Fig10 taxonomy", f"(kind, units, straddling)={list(zip(order, units, straddling))}")
    claim("Fig10 census", f"images={int(r.images)}, cases={int(r.cases)}, "
          f"acquisition units={len(tx)}, straddling={len(col)}, cases on straddling={int(cc.sum())}, "
          f"train/val/test={counts}, filename-size matches={vals}; no segmentation inference")
    save(fig, "fig10_chronoroot")


# ---------------------------------------------------------------- tables
def tables():
    def cell(v):
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return ""
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v).replace("|", "/")

    def md(df):
        rows = [[cell(v) for v in rec] for rec in df.itertuples(index=False, name=None)]
        head = "| " + " | ".join(str(c) for c in df.columns) + " |"
        sep = "|" + "|".join("---" for _ in df.columns) + "|"
        body = "\n".join("| " + " | ".join(r) + " |" for r in rows)
        return "\n".join([head, sep, body]) + "\n"

    def dump(df, name, note):
        df.to_csv(TAB / f"{name}.csv", index=False)
        txt = md(df)
        assert txt.startswith("| ") and txt.count("\n") >= len(df) + 2, f"empty table {name}"
        (TAB / f"{name}.md").write_text(f"<!-- {note} -->\n\n" + txt)
        assert (TAB / f"{name}.md").stat().st_size > 100
        print(f"wrote table {name}: {df.shape[0]}x{df.shape[1]}")

    dump(rd("A1_parse_coverage.csv"), "tab1_datasets", "Tab1 dataset + parse coverage")
    d2 = rd("D2_cross_dataset_conflicts_cropped.csv")
    d1 = rd("D1_cross_dataset_summary_cropped.csv")
    dump(d1, "tab2_conflicts", "Tab2a cross-sub-library conflict census (cropped table)")
    ch = d2[d2.class_changed | d2.rep_changed | d2.pot_changed]
    dump(ch.head(25), "tab2b_conflict_rows",
         f"Tab2b first 25 of {len(ch)} shared filenames whose label/replicate/pot disagree")
    d3 = rd("D3_shared_plants_cropped.csv")
    dump(d3, "tab2c_shared_plants",
         f"Tab2c the {len(d3)} metadata-derived plant identities shared across sub-libraries")
    print(f"    [Tab2] shared={int(d1.shared_filenames.iloc[0])} class_changed={int(d1.class_changed.iloc[0])} "
          f"rep_changed={int(d1.replicate_changed.iloc[0])} pot_changed={int(d1.pot_changed.iloc[0])} "
          f"all_stable={int(d1.all_three_stable.iloc[0])} conflict_rows={len(ch)} "
          f"distinct_plants={len(d3)}")
    dump(rd("J1_split_coverage_by_dataset.csv"), "tab3_split_coverage", "Tab3 split x dataset coverage matrix")

    p = rd("EXP_protocol.csv")[["table", "grouping", "model", "macro_f1", "sd_f1", "n_groups"]]
    pc = rd("EXP_paired_ci.csv")
    assert not pc.duplicated(["table", "model", "seed"]).any()
    pc["excludes_zero"] = pc.ci_lo_pts.gt(0) | pc.ci_hi_pts.lt(0)
    agg = (pc.groupby(["table", "model"])
           .agg(mean_delta_pts=("delta_pts", "mean"),
                ci_lo=("ci_lo_pts", "min"), ci_hi=("ci_hi_pts", "max"),
                eval_rows=("n_eval_rows", "max"), eval_plants=("n_eval_plants", "max"),
                seeds_excl0=("excludes_zero", "sum"), seeds=("seed", "size")).reset_index())
    assert not any("signflip" in c for c in agg.columns)
    dump(p.merge(agg, on=["table", "model"], how="left"), "tab4_inflation",
         "Tab4 separate CV endpoints and descriptive paired summary: ci_lo/ci_hi are the envelope "
         "of per-seed 95% bounds, not a pooled CI; eval counts are maxima. No sign-flip inference.")

    c = rd("DIAG_detector_census.csv")
    roc = rd("DIAG_dup_detector_roc.csv")
    ner = rd("DIAG_ner_duplicate_recall.csv")
    for df, recall in [(c, "plant_recall_pct"), (roc, "recall_pct"), (ner, "plant_recall_pct")]:
        undefined = df.leaking_plants_gt.isna() | df.leaking_plants_gt.eq(0)
        df.loc[undefined, recall] = np.nan
        assert df.loc[undefined, recall].isna().all()
    dump(c, "tab5_detectors", "Tab5a detector census; recall undefined (NaN) when GT is zero or absent")
    dump(roc, "tab5b_roc", "Tab5b exact/tolerance precision-recall points; GT=0 recall is NaN")
    dump(ner, "tab5c_nn_recall", "Tab5c nearest-neighbour tolerance recall; GT=0 recall is NaN")
    print(f"    [Tab5] census={len(c)} roc={len(roc)} nn={len(ner)}; undefined recalls retained as NaN")

    eq = rd("EXP_equivalence.csv")
    mult = rd("FINAL_multiplicity.csv")
    # Never propagate invalid plant-sign tests of a non-additive macro-F1 estimand.
    invalid = mult.family.str.contains(r"paired|sign.?flip", case=False, na=False)
    invalid |= mult.test.str.contains(r"paired|sign.?flip", case=False, na=False)
    mult = mult.loc[~invalid].copy()
    assert not any("signflip" in c or "min_signflip" in c for c in mult.columns)
    dump(eq, "tab6_tost", "Tab6 TOST equivalence for randomized group partitions, +/-2 pts; design-specific")
    dump(mult, "tab6b_holm", "Tab6b retained corrected families: removal controls and TOST; "
         "invalid paired macro-F1 sign-flip family excluded. Removal ranks are not unique-cause evidence.")
    claim("Tab6 families", mult.family.unique().tolist())


def main():
    for fn in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10]:
        print(f"\n=== {fn.__name__} ===")
        fn()
    print("\n=== tables ===")
    tables()
    print(f"\nDONE: {len(LOG)} figures -> {FIG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
