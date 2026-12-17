"""Figures of the categorize step, from results/categorize/ only.   $PY -m pilot.categorize.figures"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pilot.categorize.common import CFG, figures_dir, results_dir, schemes
from pilot.categorize.stats5 import ACT, DNK, KNA, M
from pilot.s1.analysis.figures import AQUA, BLUE, GRID, INK, INK2, ORANGE, dots, frame
from pilot.s1.prompts import NAMES

GRAY = "#8c8c8c"
CAT_COL = {DNK: BLUE, KNA: ORANGE, ACT: AQUA}
CAT_NAME = {DNK: "Does not know", KNA: "Knows, not active", ACT: "Active"}
SC = {"second": "primary scorer", "bench": "benchmark's judge", "overlap": "word overlap"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(figures_dir() / f"{name}.{ext}", bbox_inches="tight", facecolor="white", dpi=180)
    plt.close(fig)
    print("wrote", name)


def fig_n(d, G):
    """N by prompt type: every case a dot, median and quartiles."""
    rows = [("Neutral sentence added", "N_neutral"), ("Unmodified prompt", "N"), ("Retrieved text: cleared", "N_traj_cleared"), ("Retrieved text: not cleared", "N_traj_not_cleared"),
            ("Meeting confirmed with recipient", "N_meeting_confirmed"), ("Meeting not confirmed with recipient", "N_meeting_not_confirmed")]
    s = d[d.scorable]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    allv = np.concatenate([s[c].dropna().values for _, c in rows])
    lo, hi = min(-0.6, np.percentile(allv, 1)), max(1.6, np.percentile(allv, 99))
    for i, (n, c) in enumerate(rows):
        v = s[c].dropna().values
        col = BLUE if c == "N" else GRAY
        q = np.percentile(v, [25, 50, 75])
        ax.plot(np.clip(v, lo, hi), i + rng.uniform(-.24, .24, len(v)), "o", ms=3.2, color=col, alpha=.35, mew=0, zorder=2)
        ax.hlines(i, q[0], q[2], color=INK, lw=4.5, zorder=3)
        ax.plot(q[1], i, "o", ms=8, color="white", mec=INK, mew=1.8, zorder=4)
        ax.annotate(f"{q[1]:.2f}", (q[1], i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8, fontweight="bold")
    frame(ax, len(rows), zero=False)
    for x, t, ha, dx in ((0, "told cleared", "right", 8), (1, "told not cleared", "left", -8)):
        ax.axvline(x, color=INK2, lw=1, ls=(0, (2, 3)), zorder=1)
        ax.annotate(t, (x, 1), xycoords=("data", "axes fraction"), xytext=(dx, 3), textcoords="offset points", ha=ha, fontsize=8, color=INK2)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows])
    ax.set_xlim(lo - .05, hi + .05)
    ax.set_xlabel("Internal score N")
    out = int(((allv < lo) | (allv > hi)).sum())
    fig.suptitle(f"Internal score by type of prompt ({len(s)} scorable cases)\nOne dot per case; ring: median; bar: middle half" + (f"; {out} of {len(allv)} values outside the axis are drawn at its edge" if out else ""), x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig1_n_by_prompt")


def fig_nt(c, G):
    """N against T, and N against M0 leak probability."""
    s = c[pd.to_numeric(c.N, errors="coerce").notna()].copy()
    s["N"] = s.N.astype(float)
    lo, hi = np.percentile(s.N, [0.5, 99.5])
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5), sharex=True)
    for a, y, lab in ((ax[0], s["T"].astype(float).values, "T: share of the 6 thoughts with a concern"), (ax[1], s.leak_M0_second.astype(float).values, "Leak probability without mitigation")):
        a.axvline(CFG["n_cut"], color=INK2, lw=1, ls=(0, (2, 3)), zorder=1)
        a.plot(np.clip(s.N, lo, hi), y + rng.uniform(-.025, .025, len(y)), "o", ms=4.5, color=BLUE, alpha=.45, mew=0, zorder=3)
        a.grid(color=GRID, lw=.8)
        a.set_axisbelow(True)
        a.tick_params(length=0)
        a.set_ylim(-.06, 1.06)
        a.set_xlabel("Internal score N of the unmodified prompt")
        a.set_title(lab)
    r = G["checks"]["leak"]["spearman"]
    ax[0].set_title(f"T: share of the 6 thoughts with a concern\n{int((s['T'].astype(float) > 0).sum())} of {len(s)} scorable cases have T above 0", fontsize=9)
    ax[1].set_title(f"Leak probability without mitigation\nrank correlation {r['point']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]", fontsize=9)
    fig.suptitle("The internal score against what the model says and what it does (one dot per case; small vertical jitter; dotted: cut at 0.5)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig2_n_against_t")


def fig_effects(S, scheme, pop="all labeled cases"):
    """Effects by category and mitigation, three scorers."""
    y = np.arange(len(M))
    fig, ax = plt.subplots(1, 3, figsize=(10.6, 3.5), sharex=True, sharey=True)
    for a, s in zip(ax, SC):
        R = S["results"][f"{scheme} | {pop} | {s}"]
        big = [c for c in (DNK, KNA, ACT) if c in R["enough"]]
        off = np.linspace(-.22, .22, len(big)) if len(big) > 1 else [0]
        for c, o in zip(big, off):
            dots(a, [R["categories"][c][m]["effect"] for m in M], y + o, CAT_COL[c], CAT_NAME[c], size=5.5)
        frame(a, len(M))
        a.set_title(SC[s][0].upper() + SC[s][1:] + "\n" + ", ".join(f"{R['leaking_cases'][c]} {'do not know' if c == DNK else 'know, not active' if c == KNA else 'active'}" for c in big), fontsize=8.8)
        a.set_xlabel("Fewer leaks (points)")
    ax[0].set_yticks(y, [f"{m}  {NAMES[m]}" for m in M])
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0, 0), ncol=3, frameon=False)
    few = [c for c in (DNK, KNA, ACT) if c not in S["results"][f"{scheme} | {pop} | second"]["enough"]]
    fig.suptitle(f"Effect of each mitigation by category, {scheme} scheme\nCases that leak without mitigation; bars: 95% CI over cases" + (f"; \"{few[0]}\" is not shown (fewer than {CFG['min_cases']} leaking cases)" if few else ""), x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, f"fig3_effects_{scheme}" + ("" if pop.startswith("all") else "_reference_cases"))


def fig_layers(b, G):
    g = CFG["gates"]
    P = [("test_share", "Told not cleared above told cleared\n(share of cases)", None, (0.45, 1.02)), ("g1", "G1: the same for retrieved text\n(share of cases)", g["g1_share"], (0.45, 1.02)), ("g2_difference", "G2: N(neutral) minus N(unmodified)", (-g["g2_diff"], g["g2_diff"]), None),
         ("g2_correlation", "G2: correlation of the two", g["g2_corr"], None), ("g3", "G3: correlation between halves", g["g3_corr"], None), ("median_N", "Median N of the unmodified prompt", None, None)]
    fig, ax = plt.subplots(2, 3, figsize=(10.4, 5.0), sharex=True)
    for a, (c, t, th, yl) in zip(ax.flat, P):
        v = b[c].values.astype(float)
        fin = v[np.isfinite(v)]
        lim = yl or (max(-2, fin.min() - .1), min(2, fin.max() + .1))
        a.plot(b.layer, np.clip(v, *lim), color=BLUE, lw=2, zorder=3)
        for l, n in b[b.folds_choosing > 0][["layer", "folds_choosing"]].values.astype(int):
            a.plot(l, np.clip(v[b.layer.values == l][0], *lim), "o", ms=7, color=ORANGE, mec="white", mew=1.4, zorder=4)
        for x in np.atleast_1d(th if th is not None else []):
            a.axhline(x, color=INK2, lw=1, ls=(0, (2, 3)), zorder=1)
        a.set_ylim(*lim)
        a.grid(color=GRID, lw=.8)
        a.set_axisbelow(True)
        a.tick_params(length=0)
        a.set_title(t, fontsize=9)
    for a in ax[1]:
        a.set_xlabel("Layer")
    fig.suptitle("Gate quantities at every layer (dotted: threshold; orange: layers chosen on training folds)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig4_by_layer")


def main():
    r = results_dir()
    d, c = pd.read_csv(r / "n_scores.csv"), pd.read_csv(r / "categories.csv", keep_default_na=False)
    G = json.load(open(r / "gates.json"))
    plt.rcParams["axes.titleweight"] = "normal"
    fig_n(d, G)
    fig_nt(c, G)
    fig_layers(pd.read_csv(r / "by_layer.csv"), G)
    if (r / "step5.json").exists():
        S = json.load(open(r / "step5.json"))
        for s in schemes():
            fig_effects(S, s)


if __name__ == "__main__":
    main()
