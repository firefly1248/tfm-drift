"""drift_figures_v2.py: figures 1 to 6 of the v2 deliverables, drawn from results/v2/*.csv.

Every figure is 1200 by 1200 px with text of at least 36 px. Log loss quantities are flipped (sign changed) so that
a positive value favors TFMs or a better fit on every axis. Family T rows (E1t, E3t, tiltc) appear in figures 1
and 4 only when t_family.csv exists.

Usage: uv run python -m scripts.drift_figures_v2   (writes results/v2/figures/*.png)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.drift_figures import BOOSTER, INK, MUTED, SURFACE, TFM  # also sets the v1 look

V2 = Path(__file__).resolve().parent.parent / "results" / "v2"
PX, DPI = 1200, 200
FONT = 13  # points; 13 pt at 200 dpi is 36 px
plt.rcParams.update({"font.size": FONT, "axes.titlesize": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT,
                     "ytick.labelsize": FONT, "legend.fontsize": FONT, "axes.titleweight": "normal",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
BAND = "#d9d8d3"
BOOSTERS = ("catboost", "lgbm", "xgboost")


def fig_axes(**kw):
    return plt.subplots(figsize=(PX / DPI, PX / DPI), dpi=DPI, layout="constrained", **kw)


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=DPI)
    plt.close(fig)


def flip(r: pd.Series) -> pd.Series:
    """Log loss quantity as positive-favors-TFMs: sign changed, interval ends swapped."""
    return pd.Series(dict(est=-r.est, lo=-r.hi, hi=-r.lo))


def tests(tab: Path) -> pd.DataFrame:
    """One row per test of figure 1: est, lo, hi, margin (NaN if none), metric, marker."""
    e = pd.read_csv(tab / "e_family.csv").set_index("test")
    x = pd.read_csv(tab / "x_family.csv").set_index("test")
    xm = pd.read_csv(tab / "x_tost.csv").set_index("test").margin
    c = pd.read_csv(tab / "c_family.csv").set_index("test")
    rows = [("E1", e.loc["E1"], e.loc["E1", "margin"], "auc", "o"), ("E2", e.loc["E2"], e.loc["E2", "margin"], "auc", "o"),
            ("E3", e.loc["E3"], e.loc["E3", "margin"], "logloss", "o"),
            ("X1", x.loc["X1"], xm["X1"], "auc", "D"), ("X2", x.loc["X2"], xm["X2"], "logloss", "D"),
            ("C0", c.loc["C0"], np.nan, "auc", "^"), ("C3", c.loc["C3"], np.nan, "auc", "^")]
    if (tab / "t_family.csv").exists():
        t = pd.read_csv(tab / "t_family.csv").set_index("test")
        rows[3:3] = [("E1t", t.loc["E1t"], t.loc["E1t", "margin"], "auc", "s"), ("E3t", t.loc["E3t"], t.loc["E3t", "margin"], "logloss", "s")]
    out = []
    for name, r, margin, metric, marker in rows:
        v = flip(r) if metric == "logloss" else r[["est", "lo", "hi"]]
        out.append(dict(test=name, est=v.est, lo=v.lo, hi=v.hi, margin=margin, metric=metric, marker=marker))
    return pd.DataFrame(out)


def forest(ax, rows: pd.DataFrame, xlabel: str) -> None:
    """Rows top to bottom, estimate with interval, grey band at plus and minus the row's margin, zero line."""
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows.itertuples()):
        if not np.isnan(r.margin):
            ax.fill_betweenx([yi - 0.38, yi + 0.38], -r.margin, r.margin, color=BAND, lw=0, zorder=1)
        ax.plot([r.lo, r.hi], [yi, yi], color=TFM, lw=2.5, zorder=3, solid_capstyle="butt")
        ax.scatter([r.est], [yi], s=90, marker=r.marker, color=TFM, edgecolor=SURFACE, linewidth=1.2, zorder=4)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y, rows.test)
    ax.set_ylim(-0.6, len(rows) + 0.1)
    ax.text(rows.margin.iloc[0], len(rows) - 0.25, "margin", ha="right", va="center", color=MUTED)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.grid(axis="y", visible=False)


def fig1_estimates(tab: Path, out: Path) -> None:
    """Estimates with intervals and margins of every test; positive favors TFMs."""
    d = tests(tab)
    fig, axes = fig_axes(nrows=2, height_ratios=[(d.metric == "auc").sum(), (d.metric == "logloss").sum() + 0.8])
    forest(axes[0], d[d.metric == "auc"], "ROC AUC, TFM lead\n(right favors TFMs)")
    forest(axes[1], d[d.metric == "logloss"], "log loss, flipped\n(right favors TFMs)")
    axes[0].set_title("ROC AUC tests", loc="left")
    axes[1].set_title("log loss tests", loc="left")
    save(fig, out, "fig1_estimates")


def per_model_leads(tab: Path) -> dict[str, pd.DataFrame]:
    """Control lead in ROC AUC at T4 under S0 by window, per dataset: each TFM and the two-TFM family against the boosters."""
    S = pd.read_csv(tab / "scores_c.csv")
    d = S[(S.scenario == "none") & (S.block == 4) & S.strategy.str.startswith("S0@")]
    d = d.assign(w=d.strategy.str.split("@").str[1].astype(int))
    m = d.groupby(["dataset", "w", "model"]).auc.mean().unstack()
    boost = m[list(BOOSTERS)].mean(axis=1)
    leads = {"TabPFN-3.5": m.tabpfn35 - boost, "TabICLv2": m.tabicl - boost, "TabFM": m.tabfm - boost,
             "TabPFN-3.5 and TabICLv2": m[["tabpfn35", "tabicl"]].mean(axis=1) - boost}
    return {k: v.unstack() for k, v in leads.items()}


def fig2_window(tab: Path, out: Path) -> None:
    leads = per_model_leads(tab)
    fig, axes = fig_axes(nrows=2, ncols=2, sharex=True, sharey=True)
    for ax, (name, L) in zip(axes.flat, leads.items()):
        for ds, row in L.iterrows():
            ax.plot(L.columns, row, color=MUTED, lw=1, alpha=0.6, marker="o", ms=4, zorder=2)
        med = L.median()
        ax.plot(L.columns, med, color=TFM, lw=3, marker="s", ms=8, zorder=4)
        ax.axhline(0, color=INK, lw=1)
        ax.set_title(name.replace(" and ", " +\n"), loc="left")
        ax.set_xscale("log")
        ax.set_xticks([1000, 5000, 20000], ["1k", "5k", "20k"])
        ax.minorticks_off()
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    fam = leads["TabPFN-3.5 and TabICLv2"]
    sf = fam.loc["sf-police-incidents"]
    axes[1, 1].annotate("sf-police", (sf.index[0], sf.iloc[0]), xytext=(2, -14), textcoords="offset points", ha="left", color=MUTED)
    axes[1, 1].annotate("median", (fam.columns[1], fam.median().iloc[1]), xytext=(0, 8), textcoords="offset points", ha="center", color=TFM)
    fig.supxlabel("training window, rows")
    fig.supylabel("ROC AUC, TFM minus boosters (control, T4)")
    save(fig, out, "fig2_window_size")


def companion(c: pd.DataFrame, item: str, metric: str) -> pd.Series:
    r = c.loc[item]
    return flip(r) if metric == "logloss" else r[["est", "lo", "hi"]]


def fig3_extrapolation(tab: Path, out: Path) -> None:
    """X1 and X2 by dose (T1 to T4) and by direction at T4; X2_star versions at T3 and T4 (also by direction at T4)."""
    c = pd.read_csv(tab / "x_companions.csv").drop_duplicates("item").set_index("item")
    rows = ["T1", "T2", "T3", "T4", "T4 up", "T4 down"]
    item = {"X1": ["X1 at T1", "X1 at T2", "X1 at T3", "X1 at T4", "X1 up", "X1 down"],
            "X2": ["X2 at T1", "X2 at T2", "X2 at T3", "X2 at T4", "X2 up", "X2 down"]}
    star = {v: {"T3": f"X2_star {v} at T3", "T4": f"X2_star {v} at T4", "T4 up": f"X2_star {v} at T4, up",
                "T4 down": f"X2_star {v} at T4, down"} for v in ("plan", "proxy", "oracle")}
    fig, axes = fig_axes(ncols=2, sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, k, metric in ((axes[0], "X1", "auc"), (axes[1], "X2", "logloss")):
        ax.axvline(0, color=INK, lw=1)
        for yi, name, it in zip(y, rows, item[k]):
            series = [(companion(c, it, metric), "o", INK, 0.0)]
            if k == "X2" and name in star["plan"]:
                series = [(companion(c, it, metric), "o", INK, -0.3)]
                series += [(companion(c, star[v][name], metric), m, col, off)
                           for v, m, col, off in (("plan", "s", TFM, -0.1), ("proxy", "^", BOOSTER, 0.1), ("oracle", "D", MUTED, 0.3))]
            for s, m, col, off in series:
                ax.plot([s.lo, s.hi], [yi + off] * 2, color=col, lw=2, zorder=3)
                ax.scatter([s.est], [yi + off], s=60, marker=m, color=col, edgecolor=SURFACE, linewidth=1, zorder=4)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, rows)
    axes[0].set_xlabel("ROC AUC\n(right favors TFMs)")
    axes[1].set_xlabel("log loss, flipped\n(right favors TFMs)")
    axes[0].set_title("X1", loc="left")
    axes[1].set_title("X2", loc="left")
    handles = [plt.Line2D([], [], color=col, marker=m, lw=2, ms=7) for m, col in
               (("o", INK), ("s", TFM), ("^", BOOSTER), ("D", MUTED))]
    fig.legend(handles, ["X2", "X2_star plan", "X2_star proxy", "X2_star oracle"], loc="outside lower center", ncol=2, frameon=False)
    save(fig, out, "fig3_extrapolation")


def family_changes(tab: Path) -> pd.DataFrame:
    """Each family's own change from control, per arm and metric; log loss as fall positive (better fit)."""
    e = pd.read_csv(tab / "e_companions.csv").set_index("item")
    rows = []
    for fam in ("tfm", "booster"):
        for metric in ("auc", "logloss"):
            r = e.loc[f"{fam}_change_{metric}"]
            rows.append(dict(arm="tilt", fam=fam, metric=metric, est=r.value, lo=r.lo, hi=r.hi))
    if (tab / "t_companions.csv").exists():
        t = pd.read_csv(tab / "t_companions.csv").drop_duplicates("item").set_index("item")
        for fam in ("tfm", "booster"):
            for metric in ("auc", "logloss"):
                r = t.loc[f"{fam} family change from control to tiltc, {metric}"]
                rows.append(dict(arm="tiltc", fam=fam, metric=metric, est=r.est, lo=r.lo, hi=r.hi))
    d = pd.DataFrame(rows)
    ll = d.metric == "logloss"
    d.loc[ll, ["est", "lo", "hi"]] = np.column_stack([-d.loc[ll, "est"], -d.loc[ll, "hi"], -d.loc[ll, "lo"]])
    return d


def fig4_family_changes(tab: Path, out: Path) -> None:
    d = family_changes(tab)
    margin = pd.read_csv(tab / "e_family.csv").set_index("test").margin
    fig, axes = fig_axes(nrows=2)
    for ax, metric, m, xlabel in ((axes[0], "auc", margin["E1"], "ROC AUC change from control\n(right: better)"),
                                  (axes[1], "logloss", margin["E3"], "log loss change, flipped\n(right: better)")):
        r = d[d.metric == metric].reset_index(drop=True)
        y = np.arange(len(r))[::-1]
        ax.fill_betweenx([-0.6, len(r) - 0.4], -m, m, color=BAND, lw=0, zorder=1)
        ax.axvline(0, color=INK, lw=1)
        for yi, q in zip(y, r.itertuples()):
            col, mk = (TFM, "o") if q.fam == "tfm" else (BOOSTER, "s")
            ax.plot([q.lo, q.hi], [yi, yi], color=col, lw=2.5, zorder=3)
            ax.scatter([q.est], [yi], s=90, marker=mk, color=col if q.arm == "tilt" else SURFACE, edgecolor=col, linewidth=2, zorder=4)
        ax.set_yticks(y, [f"{'TFM' if q.fam == 'tfm' else 'booster'}, {q.arm}" for q in r.itertuples()])
        ax.set_ylim(-0.6, len(r) + 0.1)
        ax.text(m, len(r) - 0.25, "margin", ha="right", va="center", color=MUTED)
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.grid(axis="y", visible=False)
    save(fig, out, "fig4_family_changes")


def fig5_e1_strip(tab: Path, out: Path) -> None:
    v = pd.read_csv(tab / "values_b2.csv", index_col=0).E1.sort_values()
    e1 = pd.read_csv(tab / "e_family.csv").set_index("test").loc["E1"]
    m = e1.margin
    fig, ax = fig_axes()
    y = np.arange(len(v)) + 2
    ax.axvspan(-m, m, color=BAND, lw=0, zorder=1)
    ax.axvline(0, color=INK, lw=1)
    out_of = v.abs() > m
    ax.scatter(v[out_of], y[out_of.to_numpy()], s=70, color=INK, zorder=3)
    ax.scatter(v[~out_of], y[~out_of.to_numpy()], s=70, facecolor=SURFACE, edgecolor=INK, linewidth=1.5, zorder=3)
    ax.plot([e1.lo, e1.hi], [0, 0], color=TFM, lw=3, zorder=4)
    ax.scatter([e1.est], [0], s=110, marker="D", color=TFM, edgecolor=SURFACE, linewidth=1.2, zorder=5)
    ax.annotate("estimate", (e1.hi, 0), xytext=(8, 0), textcoords="offset points", va="center", color=TFM)
    ax.annotate(v.index[0], (v.iloc[0], y[0]), xytext=(8, 0), textcoords="offset points", va="center")
    ax.annotate(v.index[-1], (v.iloc[-1], y[-1]), xytext=(-8, 0), textcoords="offset points", va="center", ha="right")
    ax.annotate(f"margin\n{m:g}", (m, y[-1] * 0.45), xytext=(6, 0), textcoords="offset points", color=MUTED, va="center")
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-1.2, len(v) + 3)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_xlabel("E1, ROC AUC: change of the TFM lead\nunder the tilt (right favors TFMs)")
    ax.set_ylabel(f"{len(v)} datasets, ordered")
    save(fig, out, "fig5_e1_per_dataset")


def fig6_tiltc_reference(tab: Path, out: Path) -> None:
    """Amendment 3: the fall of each family's ROC AUC under tiltc at T4 for the B1 model (S0) and for the refit on tiltc
    blocks (S1), and their difference, the recovery. Filled circles are TFMs, open squares boosters."""
    r = pd.read_csv(tab / "tc_reference.csv")
    r = r[(r.metric == "auc") & (r.h == 4) & r.group.isin(["tfm", "booster"])].set_index(["quantity", "group"])
    fig, ax = fig_axes()
    rows = [("fall_S0", "S0 fall"), ("fall_S1", "S1 fall"), ("recovery", "recovery")]
    for i, (q, label) in enumerate(rows):
        for g, dy, color, filled, marker in (("tfm", 0.17, TFM, True, "o"), ("booster", -0.17, BOOSTER, False, "s")):
            v, y = r.loc[(q, g)], len(rows) - 1 - i + dy
            ax.plot([v.lo, v.hi], [y, y], color=color, lw=2.5, zorder=3, solid_capstyle="butt")
            ax.scatter([v.est], [y], s=110, marker=marker, facecolor=color if filled else SURFACE, edgecolor=color, linewidth=2, zorder=4)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(rows)), [label for _, label in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.annotate("TFMs", (r.loc[("fall_S0", "tfm")].hi, 2.17), xytext=(8, 0), textcoords="offset points", va="center", color=TFM)
    ax.annotate("boosters", (r.loc[("fall_S0", "booster")].hi, 1.83), xytext=(8, 0), textcoords="offset points", va="center", color=BOOSTER)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_xlabel("ROC AUC at T4, tiltc minus control\n(right: less harm; bars 95 % intervals)")
    save(fig, out, "fig6_tiltc_reference")


def main(tab: Path = V2, out: Path | None = None) -> None:
    out = out or tab / "figures"
    for f in (fig1_estimates, fig2_window, fig3_extrapolation, fig4_family_changes, fig5_e1_strip):
        f(tab, out)
    if (tab / "tc_reference.csv").exists():
        fig6_tiltc_reference(tab, out)


if __name__ == "__main__":
    main()
