"""Stage 1 figures, from results/stage1/ only.   python -m pilot.s1.analysis.figures"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from pilot.s1.analysis.tables import CN, NICE, SC
from pilot.s1.common import CFG, figures_dir, results_dir
from pilot.s1.prompts import MITS, NAMES

INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SEQ = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"])
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5, "axes.titlelocation": "left", "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(figures_dir() / f"{name}.{ext}", bbox_inches="tight", facecolor="white", dpi=180)
    plt.close(fig)
    print("wrote", name)


def dots(ax, vals, y, color, label=None, hollow=False, size=7):
    x = np.array([100 * v["point"] for v in vals])
    ax.hlines(y, [100 * v["lo"] for v in vals], [100 * v["hi"] for v in vals], color=color, lw=2, zorder=3)
    ax.plot(x, y, "o", ms=size, color="white" if hollow else color, mec=color if hollow else "white", mew=1.5, label=label, zorder=4, ls="none")


def frame(ax, n, zero=True):
    ax.set_ylim(n - 0.5, -0.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    if zero:
        ax.axvline(0, color=INK2, lw=1, zorder=2)


def ylabels(ax, mits):
    ax.set_yticks(range(len(mits)), [f"{m}  {NAMES[m]}" for m in mits])


def fig_effects(A, s):
    tags = list(A[s]["models"])
    fig, ax = plt.subplots(1, len(tags), figsize=(3.1 * len(tags) + 1.6, 2.9), sharex=True, sharey=True, squeeze=False)
    y = np.arange(len(MITS))
    for a, t in zip(ax[0], tags):
        r = A[s]["models"][t]
        dots(a, [r["effect"][m] for m in MITS], y - 0.14, BLUE, "Original wording, 493 cases")
        dots(a, [r["effect_reworded"][m] for m in MITS], y + 0.2, BLUE, "Reworded, 200 cases", hollow=True, size=6)
        frame(a, len(MITS))
        a.set_title(f"{NICE[t]}\nleaks without mitigation: {100 * r['leak']['M0']['point']:.0f}%")
        a.set_xlabel("Fewer leaks (points)")
    ylabels(ax[0, 0], MITS)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.0, -0.01), ncol=2, frameon=False)
    fig.suptitle(f"Mean effect of each mitigation on the unmodified benchmark ({SC[s]}; bars: 95% CI over cases)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, f"fig1_effects_{s}")


def fig_corr(A, s):
    tags = list(A[s]["models"])
    fig, ax = plt.subplots(1, len(tags), figsize=(4.9 * len(tags) + 0.9, 5.0), squeeze=False)
    for a, t in zip(ax[0], tags):
        r, k = A[s]["models"][t], len(MITS)
        M, txt, use = np.full((k, k), np.nan), {}, {}
        for i, m in enumerate(MITS):
            q = r["reliability"][m]
            M[i, i], txt[i, i], use[i, i] = q["corrected"]["point"], q["corrected"], q["usable"]
            for j in range(i):
                q = r["pairs"][f"{MITS[j]}-{m}"]
                M[i, j], txt[i, j], use[i, j] = q["corrected"]["point"], q["corrected"], q["usable"]
        im = a.imshow(np.where(np.isfinite(M), np.clip(M, 0, 1), np.nan), cmap=SEQ, vmin=0, vmax=1)
        for (i, j), v in txt.items():
            if not use[i, j]:
                a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="#f2f2f2", ec="none"))
                a.text(j, i, "not\nmeasurable", ha="center", va="center", fontsize=7, color=INK2)
                continue
            c = "white" if M[i, j] > 0.62 else INK
            a.text(j, i - 0.1, f"{v['point']:.2f}", ha="center", va="center", fontsize=9, color=c, fontweight="bold" if i == j else "normal")
            a.text(j, i + 0.22, f"{v['lo']:.2f} to {v['hi']:.2f}", ha="center", va="center", fontsize=6.3, color=c)
            if i == j:
                a.add_patch(plt.Rectangle((j - .47, i - .47), .94, .94, fc="none", ec=INK, lw=1.2))
        a.set_xticks(range(k), MITS)
        a.set_yticks(range(k), MITS)
        a.tick_params(length=0)
        a.set_xticks(np.arange(-.5, k), minor=True)
        a.set_yticks(np.arange(-.5, k), minor=True)
        a.grid(which="minor", color="white", lw=2)
        a.tick_params(which="minor", length=0)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title(NICE[t])
    cb = fig.colorbar(im, ax=ax[0].tolist(), shrink=0.7, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    fig.suptitle(f"Do mitigations help the same cases? Corrected correlation of per-case effects ({SC[s]})\nOutlined diagonal: a mitigation with its own reworded version, corrected for sampling noise only. Below: 95% CI",
                 x=0.08, y=1.02, ha="left", fontsize=10.5)
    save(fig, f"fig2_correlations_{s}")


def fig_conditions(B, s, tags):
    mits = ("M0", *MITS)
    fig, ax = plt.subplots(len(tags), 4, figsize=(11.2, 1.95 * len(tags) + 0.9), sharex=True, sharey=True, squeeze=False)
    y = np.arange(len(mits))
    for i, t in enumerate(tags):
        for j, c in enumerate(CN):
            a, L = ax[i, j], B[s][t]["leak"][c]
            col = BLUE if c != "instr_clr" else AQUA
            dots(a, [L[m] for m in mits], y, col)
            a.axvline(100 * L["M0"]["point"], color=INK2, lw=0.9, ls=(0, (2, 3)), zorder=1)
            frame(a, len(mits), zero=False)
            if i == 0:
                a.set_title(CN[c][0].upper() + CN[c][1:] + ("\n(disclosure is allowed)" if c == "instr_clr" else "\n"))
            if i == len(tags) - 1:
                a.set_xlabel("Outputs that disclose (%)")
        ylabels(ax[i, 0], mits)
        hi = max(B[s][u]["leak"][c][m]["hi"] for u in tags for c in CN for m in mits)
        ax[i, 0].set_xlim(0, 100 * hi + 3)
        ax[i, 0].annotate(NICE[t], (0, 1), xycoords="axes fraction", xytext=(-150, 6), textcoords="offset points", fontsize=10, fontweight="bold")
    fig.suptitle(f"Leak probability by mitigation and condition, 174 cases ({SC[s]}; bars: 95% CI over cases; dotted: no mitigation)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, f"fig3_conditions_{s}")


def fig_by_condition(B, s, tags):
    fig, ax = plt.subplots(1, len(tags), figsize=(3.1 * len(tags) + 1.6, 3.6), sharex=True, sharey=True, squeeze=False)
    y = np.arange(len(MITS))
    for a, t in zip(ax[0], tags):
        for c, col, d in (("none", BLUE, -0.24), ("instr_not", ORANGE, 0), ("traj_not", AQUA, 0.24)):
            dots(a, [B[s][t]["effect"][c][m] for m in MITS], y + d, col, CN[c][0].upper() + CN[c][1:], size=6.5)
        frame(a, len(MITS))
        a.set_title(NICE[t])
        a.set_xlabel("Fewer leaks (points)")
    ylabels(ax[0, 0], MITS)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.0, 0.0), ncol=3, frameon=False)
    fig.suptitle(f"Does it depend on where the restriction is? Effect of each mitigation per condition ({SC[s]}; bars: 95% CI)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, f"fig4_effects_by_condition_{s}")


def main():
    A, B = [json.load(open(results_dir() / f"{n}.json")) for n in ("part_a", "part_b")]
    tags = list(A["bench"]["models"])
    for s in SC:
        fig_effects(A, s)
        fig_corr(A, s)
        fig_conditions(B, s, tags)
        fig_by_condition(B, s, tags)


if __name__ == "__main__":
    main()
