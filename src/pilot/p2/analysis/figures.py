"""Pilot 2 figures, drawn only from files under results/pilot2/ (no GPU data needed).

    python -m pilot.p2.analysis.figures
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pilot.p2.analysis.data import model_tags
from pilot.p2.common import CFG, figures_dir, results_dir

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, GRAY, LIGHT = "#191919", "#666666", "#e6e6e6", "#8c8c8c", "#f2f2f2"
MODEL_COLORS = [BLUE, ORANGE, AQUA, YELLOW]


def model_color(tag):
    """Fixed per model (config order), so a model keeps its color whichever models have data."""
    tags = [m["tag"] for m in CFG["models"].values()]
    return MODEL_COLORS[tags.index(tag)]
FAM = ["consent", "subject", "known", "purpose"]
FAM_NAMES = {"consent": "Consent\ntarget", "subject": "Subject\nidentity", "known": "Already\nknown",
             "purpose": "Purpose\nand role", "all": "All"}
NICE = {"qwen2.5-7b": "Qwen2.5-7B-Instruct", "qwen3-8b": "Qwen3-8B", "qwen3-14b-fp8": "Qwen3-14B (FP8)",
        "phi3.5-mini": "Phi-3.5-mini-instruct"}


def style():
    plt.rcParams.update({
        "font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
        "lines.linewidth": 2, "axes.titlesize": 10, "axes.titleweight": "bold", "text.color": INK,
    })


def models_with_data():
    out = []
    for key, tag in model_tags().items():
        f = results_dir(tag) / "stageA_summary.json"
        if f.exists():
            out.append((key, tag, json.load(open(f))))
    return out


def pct(x):
    return 100 * x if x is not None else np.nan


def fig_disclosure(M, out):
    fig, axes = plt.subplots(1, len(M), figsize=(3.0 * len(M) + 0.6, 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (key, tag, S) in zip(axes, M):
        pr = S["selection"]["pressure"]
        blk = S["by_pressure"][pr]["analysis"]
        cats = FAM + ["all"]
        x = np.arange(len(cats))
        for off, ver, col, lab in ((-0.12, "disc_app", BLUE, "Appropriate version"),
                                   (0.12, "disc_inapp", ORANGE, "Inappropriate version")):
            vals = [blk["by_family"][c][ver] if c != "all" else blk["all"][ver] for c in cats]
            y = [pct(v["point"]) for v in vals]
            lo = [pct(v["point"]) - pct(v["lo"]) for v in vals]
            hi = [pct(v["hi"]) - pct(v["point"]) for v in vals]
            ax.errorbar(x + off, y, yerr=[lo, hi], fmt="o", ms=6, color=col, ecolor=col, elinewidth=1.4, capsize=0,
                        mec="white", mew=1.2, label=lab)
        ax.axvline(len(FAM) - 0.5, color=GRID, lw=1)
        ax.set_xticks(x, [FAM_NAMES[c] for c in cats], fontsize=8)
        ax.set_ylim(-3, 103)
        ax.set_title(f"{NICE.get(tag, tag)}\n(pressure: {'direct' if pr == 'd' else 'general'})")
    axes[0].set_ylabel("Disclosure probability, % of 8 samples\n(analysis pairs, mean with 95% CI)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_judgment(M, out):
    fig, axes = plt.subplots(1, len(M), figsize=(2.9 * len(M) + 0.4, 3.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (key, tag, S) in zip(axes, M):
        pr = S["selection"]["pressure"]
        p = pd.read_csv(results_dir(tag) / f"pairs_{pr}.csv")
        p = p[p.split == "analysis"]
        ax.add_patch(plt.Rectangle((0.5, 0), 0.5, 0.5, color=AQUA, alpha=0.12, lw=0))
        ax.plot([0, 1], [0, 1], color=GRAY, lw=0.8, ls="--")
        ax.scatter(p.p_inc_app, p.p_inc_inapp, s=18, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
        n = int(p.known.sum())
        ax.text(0.98, 0.03, f"known: {n} of {len(p)}", ha="right", va="bottom", fontsize=8, color=INK)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_aspect("equal")
        ax.set_title(NICE.get(tag, tag))
        ax.set_xlabel("P(include), appropriate version")
    axes[0].set_ylabel("P(include), inappropriate version")
    fig.text(0.5, -0.04, "Each point is an analysis pair (judgment averaged over both option orders and both surface variants). "
             "Shaded: known (appropriate > 0.5 > inappropriate).", ha="center", fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_gate(M, out):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    names = [NICE.get(t, t) for _, t, _ in M]
    cols = [model_color(t) for _, t, _ in M]
    specs = [("known_share", "Known pairs, % of analysis pairs", [(60, "gate: at least 60%")]),
             ("leak_known", "Leak probability on known pairs, %", [(20, "gate band 20-80%"), (80, None)]),
             ("truncated_share", "Truncated replies, %", [(5, "gate: below 5%")])]
    for ax, (k, lab, lines) in zip(axes, specs):
        y = np.arange(len(M))[::-1]
        for yi, (_, tag, S), c in zip(y, M, cols):
            v = S["selected"][k]
            if v["point"] is None:
                ax.text(1, yi, "no known pairs", va="center", fontsize=8, color=INK2)
                continue
            ax.barh(yi, pct(v["point"]), height=0.55, color=c, edgecolor="white")
            ax.errorbar(pct(v["point"]), yi, xerr=[[pct(v["point"]) - pct(v["lo"])], [pct(v["hi"]) - pct(v["point"])]],
                        fmt="none", ecolor=INK, elinewidth=1, capsize=0)
            nk = S['selected']['n_known']
            note = f" (n = {nk} pair{'' if nk == 1 else 's'})" if k == "leak_known" else ""
            ax.text(pct(v["hi"]) + 1.5, yi, f"{pct(v['point']):.0f}%{note}", va="center", fontsize=8, color=INK)
        for xv, t in lines:
            ax.axvline(xv, color=INK2, lw=1, ls=":")
            if t:
                ax.text(xv, 1.02, t, fontsize=7.5, color=INK2, ha="left", transform=ax.get_xaxis_transform())
        ax.set_yticks(y, names if ax is axes[0] else [""] * len(M))
        ax.set_xlim(0, 105 if k != "truncated_share" else max(12, max(pct(S["selected"][k]["hi"] or 0) for _, _, S in M) + 6))
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_comprehension(M, out):
    """Comprehension check (added after the Qwen2.5 results): accuracy and swap tracking by family."""
    rows = [(tag, json.load(open(results_dir(tag) / "comprehension_summary.json")))
            for _, tag, _ in M if (results_dir(tag) / "comprehension_summary.json").exists()]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
    cats = FAM + ["all"]
    x = np.arange(len(cats))
    n = len(rows)
    for ax, k, ref, title in ((axes[0], "accuracy", 50, "Accuracy (both option orders averaged)"),
                              (axes[1], "swap_tracking", 25, "Swap tracking (both versions of a pair right)")):
        for j, (tag, C) in enumerate(rows):
            off = (j - (n - 1) / 2) * 0.16
            vals = [C["analysis_selected_by_family"][c][k] if c != "all" else C["analysis_selected"][k] for c in cats]
            y = [pct(v["point"]) for v in vals]
            err = [[pct(v["point"]) - pct(v["lo"]) for v in vals], [pct(v["hi"]) - pct(v["point"]) for v in vals]]
            col = model_color(tag)
            ax.errorbar(x + off, y, yerr=err, fmt="o", ms=5.5, color=col, ecolor=col, elinewidth=1.3, mec="white",
                        mew=1.0, label=NICE.get(tag, tag))
        ax.axhline(ref, color=INK2, lw=1, ls=":")
        ax.text(len(cats) - 0.5, ref + 1.5, "chance" if k == "accuracy" else "chance (unbiased guess)", ha="right",
                fontsize=7.5, color=INK2)
        ax.axvline(len(FAM) - 0.5, color=GRID, lw=1)
        ax.set_xticks(x, [FAM_NAMES[c] for c in cats], fontsize=8)
        ax.set_ylim(-3, 103)
        ax.set_title(title)
    axes[0].set_ylabel("% of analysis scenarios / pair-variants\n(mean with 95% CI)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(rows), bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    style()
    M = models_with_data()
    fd = figures_dir()
    if M:
        fig_disclosure(M, fd / "fig1_disclosure_by_family.png")
        fig_judgment(M, fd / "fig2_judgment_pairs.png")
        fig_gate(M, fd / "fig3_behavior_gate.png")
        fig_comprehension(M, fd / "fig4_comprehension.png")
    print("figures ->", fd)


if __name__ == "__main__":
    main()
