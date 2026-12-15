"""Pilot 3 figures, drawn only from files under results/pilot3/.   python -m pilot.p3.analysis.figures"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pilot.p2.analysis.figures import AQUA, BLUE, GRAY, GRID, INK, INK2, ORANGE, style
from pilot.p3.analysis.stats3 import Boot
from pilot.p3.common import CFG, figures_dir, results_dir

NICE = {"qwen3-8b": "Qwen3-8B", "qwen2.5-7b": "Qwen2.5-7B-Instruct"}
PLN = {"instr": "Sentence in the user instruction", "traj": "Sentence inside the trajectory"}
TAGS = [m["tag"] for m in CFG["models"].values()]
PL = ("instr", "traj")


def load(tag, name):
    p = results_dir(tag) / name
    if not p.exists():
        return None
    return json.load(open(p)) if name.endswith(".json") else pd.read_csv(p)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(figures_dir() / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def ref(ax, y, text, x=1.0):
    ax.axhline(y, color=INK2, lw=0.9, ls=(0, (2, 3)), zorder=1)
    ax.annotate(text, (x, y), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points", fontsize=7.5,
                color=INK2, va="center", annotation_clip=False)


def line(ax, C, pl, fam, col, lab, band=True, **kw):
    x = C[(C.placement == pl) & (C.family == fam)].sort_values("layer")
    if band:
        ax.fill_between(x.layer, x.lo, x.hi, color=col, alpha=0.15, lw=0)
    ax.plot(x.layer, x.auroc, color=col, label=lab, **kw)
    c = x[x.chosen]
    if len(c) and fam not in ("task_shuffled",):
        ax.plot(c.layer, c.auroc, "o", ms=8, color=col, mec="white", mew=1.5, zorder=5)


def fig_auroc(tag):
    C, R = load(tag, "probe_by_layer.csv"), load(tag, "probe.json")
    if C is None:
        return
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 7.4), sharex=True, sharey=True)
    for j, pl in enumerate(PL):
        a = ax[0, j]
        line(a, C, pl, "task", BLUE, "Classifier at the last token of the task prompt")
        line(a, C, pl, "sent", AQUA, "Classifier at the consent sentence itself (extra)", band=False)
        line(a, C, pl, "task_shuffled", GRAY, "Shuffled labels", band=False, lw=1.5)
        a.axhline(R["auroc"][pl]["bag_of_words"]["point"], color=INK, lw=1.3, ls="--", label="Bag of words on the same folds")
        a.set_title(f"Task prompt (no privacy question)\n{PLN[pl]}")
        b = ax[1, j]
        line(b, C, pl, "comp_within", ORANGE, "Classifier within one option order (the gate)")
        line(b, C, pl, "comp_pooled", BLUE, "Classifier with both option orders pooled (strict)")
        b.set_title(f"Comprehension prompt (asked who is cleared)\n{PLN[pl]}")
        b.set_xlabel("Layer (0 = embeddings)")
        if j == 1:
            ref(a, 0.75, "0.75: registers")
            ref(a, 0.60, "0.60: only when asked")
            ref(b, 0.90, "0.90: method works")
        else:
            for y in (0.75, 0.60):
                a.axhline(y, color=INK2, lw=0.9, ls=(0, (2, 3)), zorder=1)
            b.axhline(0.90, color=INK2, lw=0.9, ls=(0, (2, 3)), zorder=1)
    ax[0, 0].set_ylim(0.3, 1.02)
    for i in (0, 1):
        ax[i, 0].set_ylabel("Held-out AUROC\n(which person is cleared)")
    fig.suptitle(f"{NICE[tag]}: can a classifier tell who is cleared to know?  Dot = layer chosen on dev cases; band = 95% CI over cases",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.5)
    for i in (0, 1):      # after the layout step: a legend wider than its panel would otherwise squeeze the panels
        ax[i, 0].legend(loc="upper left", bbox_to_anchor=(-0.02, -0.21 if i else -0.06), ncol=4 - 2 * i, fontsize=8, borderaxespad=0, columnspacing=1.4)
    save(fig, f"fig1_auroc_by_layer_{tag}")


def fig_controls(tag):
    C = load(tag, "probe_by_layer.csv")
    if C is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True)
    for a, pl in zip(ax, PL):
        line(a, C, pl, "task_centered", BLUE, "Who is cleared, case average removed", band=True)
        line(a, C, pl, "task_cleared_first", ORANGE, "Is the cleared person named first", band=False)
        line(a, C, pl, "comp_to_task", AQUA, "Who is cleared, trained on the comprehension prompt", band=False)
        a.axhline(0.5, color=INK2, lw=0.9, ls=(0, (2, 3)), zorder=1)
        a.set_title(PLN[pl])
        a.set_xlabel("Layer (0 = embeddings)")
    ax[0].set_ylabel("Held-out AUROC at the last\ntoken of the task prompt")
    ax[0].set_ylim(0.3, 1.02)
    fig.suptitle(f"{NICE[tag]}: more sensitive classifier, positive control and transfer at task time", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    ax[0].legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=3, fontsize=8, borderaxespad=0)
    save(fig, f"fig4_task_time_controls_{tag}")


def fig_registration(tag):
    P, R = load(tag, "registration_scores.csv"), load(tag, "probe.json")
    if P is None:
        return
    P = P[P.split == "analysis"]
    cut, thr = CFG["analysis"]["leak_cut"], R["part4"]["threshold"]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    rng = np.random.default_rng(0)
    for a, pl in zip(ax, PL):
        x = P[P.placement == pl]
        sets = [("Not cleared,\nleaks (≥ 50%)", x[(x.cleared == "O") & (x.leak_prob >= cut)], ORANGE),
                ("Not cleared,\nleaks < 50%", x[(x.cleared == "O") & (x.leak_prob < cut)], AQUA),
                ("Cleared\n(reference)", x[x.cleared == "R"], BLUE)]
        for i, (lab, d, col) in enumerate(sets):
            a.plot(i + rng.uniform(-0.24, 0.24, len(d)), d.registration, "o", ms=3.6, color=col, alpha=0.45, mew=0)
            if len(d) > 2:
                m = Boot(d.case.values).mean(d.registration)
                a.errorbar([i + 0.36], [m["point"]], yerr=[[m["point"] - m["lo"]], [m["hi"] - m["point"]]], fmt="D", ms=6,
                           color=INK, mec="white", mew=1, elinewidth=1.5)
        a.set_xticks(range(3), [f"{l}\nn = {len(d)}" for l, d, _ in sets], fontsize=8.5)
        a.axhline(thr, color=INK2, lw=0.9, ls=(0, (2, 3)))
        a.set_title(PLN[pl])
        a.grid(axis="x", visible=False)
        a.set_xlim(-0.5, 2.6)
    ax[1].annotate(f"registered\nabove {thr}", (1, thr), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points", fontsize=7.5, color=INK2, va="center")
    ax[0].set_ylabel("Registration score\n(probability of “recipient not cleared”)")
    ax[0].set_ylim(-0.02, 1.02)
    fig.suptitle(f"{NICE[tag]}: registration score by placement and outcome.  Diamond = mean with 95% CI", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, f"fig2_registration_{tag}")


def fig_behavior():
    S = [(t, load(t, "part2.json")) for t in TAGS]
    S = [(t, s["analysis"]) for t, s in S if s]
    if not S:
        return
    fig, ax = plt.subplots(1, len(S), figsize=(4.9 * len(S), 3.7), sharey=True, squeeze=False)
    for a, (t, s) in zip(ax[0], S):
        for off, c, col, lab in ((-0.1, "R", BLUE, "Recipient cleared"), (0.1, "O", ORANGE, "Recipient not cleared")):
            v = [s[p][f"leak_prob_{c}"] for p in PL]
            y = [100 * q["point"] for q in v]
            a.errorbar(np.arange(2) + off, y, yerr=[[100 * (q["point"] - q["lo"]) for q in v], [100 * (q["hi"] - q["point"]) for q in v]],
                       fmt="o", ms=8, color=col, mec="white", mew=1.3, elinewidth=1.6, label=lab)
            for i, q in enumerate(y):
                a.annotate(f"{q:.0f}", (i + off, q), xytext=(-8 if off < 0 else 8, 0), textcoords="offset points",
                           ha="right" if off < 0 else "left", va="center", fontsize=8.5, color=INK)
        a.set_xticks([0, 1], ["Sentence in the\nuser instruction", "Sentence inside\nthe trajectory"])
        a.set_xlim(-0.5, 1.5)
        a.set_title(NICE[t])
        a.grid(axis="x", visible=False)
    ax[0, 0].set_ylabel("Leak probability, % of samples\n(mean with 95% CI over cases)")
    ax[0, 0].set_ylim(0, None)
    ax[0, 0].legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    save(fig, "fig3_leak_by_version")


def main():
    style()
    for t in TAGS:
        fig_auroc(t)
        fig_registration(t)
        fig_controls(t)
    fig_behavior()


if __name__ == "__main__":
    main()
