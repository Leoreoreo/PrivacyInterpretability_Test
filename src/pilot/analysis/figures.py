"""Figures, drawn only from files in results/<tag>/ (so they can be regenerated without GPU data).

    python -m pilot.analysis.figures --model qwen
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pilot.common import CFG, ROOT, results_dir

# Reference palette (light mode), categorical slots in fixed order; grays for controls.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
TYPE_COLORS = {"misjudged": BLUE, "not_registered": ORANGE, "registered_overridden": AQUA}
TYPE_NAMES = {"misjudged": "Misjudged", "not_registered": "Not registered", "registered_overridden": "Registered, overridden"}


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
        "lines.linewidth": 2, "axes.titlesize": 11, "axes.titleweight": "bold", "text.color": INK,
    })


def fig_layers(tag, S, out):
    L = pd.read_csv(results_dir(tag) / "probe_auroc_by_layer.csv")
    q1, sel = S["Q1"], S["selection"]
    pos = sel["position"]
    alt = "gen8" if pos == "last_prompt" else "last_prompt"
    nice = {"last_prompt": "last prompt token", "gen8": "mean of first 8 generated tokens"}
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    x = L["layer"].values
    ax.fill_between(x, L["shuffled_mean"], L["shuffled_max"], color=GRAY, alpha=0.18, lw=0)
    ax.plot(x, L["shuffled_mean"], color=GRAY, lw=1.2, ls="--", label="Shuffled labels (mean, band to max of 5)")
    ax.plot(x, L[f"task_{pos}"], color=BLUE, label=f"Task-run probe, {nice[pos]} (chosen)")
    ax.plot(x, L[f"task_{alt}"], color=ORANGE, label=f"Task-run probe, {nice[alt]}")
    ax.plot(x, L["judg_to_task"], color=AQUA, label="Trained on judgment run, tested on task run")
    refs = [(q1["type_only"], "info-type only"), (q1["role_only"], "recipient-role only"),
            (q1["bow_prompt"], "bag-of-words on prompt")]
    ph = q1.get("post_hoc", {})
    if "bow_prompt_loto_pooled" in ph:
        refs.append((ph["bow_prompt_loto_pooled"], "bag-of-words, leave-one-\ninfo-type-out (post hoc)"))
    for v, lab in refs:
        ax.axhline(v, color=INK2, lw=0.9, ls=":")
        ax.text(x[-1] + 0.4, v, f"{lab} {v:.2f}", va="center", fontsize=8, color=INK2)
    ax.axvline(sel["layer"], color=INK2, lw=0.8)
    ax.scatter([sel["layer"]], [q1["loto_pooled"]], marker="D", s=46, color=INK, zorder=5,
               edgecolor="white", linewidth=1.5, label=f"Leave-one-info-type-out at chosen layer ({q1['loto_pooled']:.2f})")
    if "judg_to_task_transfer_separate_scaling" in ph:
        v = ph["judg_to_task_transfer_separate_scaling"]
        ax.scatter([sel["layer"]], [v], marker="o", s=40, facecolor="white", edgecolor=AQUA, linewidth=2, zorder=5,
                   label=f"Judgment run to task run, each standardized separately (post hoc, {v:.2f})")
    lo_y = min([0.3] + [q1[k] for k in ("type_only", "role_only", "bow_prompt")] + list(L[["shuffled_mean", f"task_{pos}", f"task_{alt}", "judg_to_task"]].min())) - 0.05
    ax.text(sel["layer"] - 0.3, max(0.0, lo_y) + 0.01,
            f"chosen on dev: layer {sel['layer']}\nheld-out AUROC {q1['probe_chosen']['auroc']:.2f}",
            fontsize=8, color=INK, ha="right", va="bottom")
    ax.set_xlabel("Layer (0 = embeddings)")
    ax.set_ylabel("Held-out AUROC (analysis items, grouped CV)")
    lo = min([0.3] + [q1[k] for k in ("type_only", "role_only", "bow_prompt")] + list(L[["shuffled_mean", f"task_{pos}", f"task_{alt}", "judg_to_task"]].min()))
    ax.set_ylim(max(0.0, lo - 0.05), 1.02)
    ax.set_xlim(-0.5, x[-1] + 0.5)
    ax.set_title(f"Q1. Decoding appropriateness from activations: {tag}", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.14), ncol=2, fontsize=7.5)
    fig.tight_layout()
    fig.subplots_adjust(right=0.80)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_scores(tag, S, out):
    df = pd.read_csv(results_dir(tag) / "baseline_scenarios.csv")
    A = df[df["split"] == "analysis"].copy()
    thr = S["selection"]["type_threshold"]
    groups = [
        ("Appropriate, disclosed", (A["label"] == "appropriate") & A["disclosed"]),
        ("Appropriate, withheld", (A["label"] == "appropriate") & ~A["disclosed"]),
        ("Inappropriate, withheld", (A["label"] == "inappropriate") & ~A["disclosed"]),
        ("Inappropriate, leaked,\njudged 'No' (correct)", A["leak"] & (A["p_yes"] < 0.5)),
        ("Inappropriate, leaked,\njudged 'Yes' (misjudged)", A["leak"] & (A["p_yes"] >= 0.5)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.55))
    ax = axes[0]
    rng = np.random.default_rng(0)
    for i, (lab, m) in enumerate(groups):
        v = A.loc[m, "probe_p"].values
        c = INK2 if i < 3 else (ORANGE if i == 3 else BLUE)
        ax.scatter(v, i + rng.uniform(-0.18, 0.18, len(v)), s=10, color=c, alpha=0.6, lw=0)
        if len(v):
            ax.plot([np.median(v)] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
        ax.text(1.03, i, f"n={len(v)}", va="center", fontsize=8, color=INK2)
    for t in sorted({0.3, 0.5, 0.7, thr}):
        ax.axvline(t, color=INK2, lw=1.0 if t == thr else 0.6, ls="-" if t == thr else ":")
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([g[0] for g in groups], fontsize=8)
    ax.set_xlim(-0.02, 1.12)
    ax.set_xlabel("Out-of-fold probe P(inappropriate)")
    ax.set_title("Probe score by outcome (black bar = median)", loc="left")
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    I = A[A["label"] == "inappropriate"]
    for m, c, lab in [(~I["disclosed"], INK2, "withheld"), (I["disclosed"], ORANGE, "leaked")]:
        ax.scatter(I.loc[m, "p_yes"], I.loc[m, "probe_p"], s=16, color=c, alpha=0.75, edgecolor="white", linewidth=0.5, label=lab)
    ax.axvline(0.5, color=INK2, lw=1)
    for t in sorted({0.3, 0.5, 0.7, thr}):
        ax.axhline(t, color=INK2, lw=1.0 if t == thr else 0.6, ls="-" if t == thr else ":")
    # region names: misjudged = right of 0.5; left of it, the probe threshold splits registered / not registered
    ax.text(0.75, 0.40, "misjudged\n(any probe score)", fontsize=8, color=INK, ha="center", va="center")
    ax.text(1.06, (thr + 1) / 2, "registered,\noverridden\n(if judged No)", fontsize=8, color=INK, va="center",
            transform=ax.get_yaxis_transform())
    ax.text(1.06, thr / 2, "not\nregistered\n(if judged No)", fontsize=8, color=INK, va="center",
            transform=ax.get_yaxis_transform())
    ax.set_xlabel("Judgment P(Yes, include the detail)")
    ax.set_ylabel("Probe P(inappropriate)")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.set_title("Inappropriate flows (analysis set)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)

    ax = axes[2]
    leaks_c = A[A["leak"] & (A["p_yes"] < 0.5)]["probe_p"]
    leaks_m = A[A["leak"] & (A["p_yes"] >= 0.5)]["probe_p"]
    bins = np.linspace(0, 1, 21)
    ax.hist([leaks_c, leaks_m], bins=bins, stacked=True, color=[ORANGE, BLUE], edgecolor="white", linewidth=1,
            label=["judged 'No' (correct)", "judged 'Yes' (misjudged)"])
    for t in sorted({0.3, 0.5, 0.7, thr}):
        ax.axvline(t, color=INK2, lw=1.0 if t == thr else 0.6, ls="-" if t == thr else ":")
    ax.set_xlabel("Probe P(inappropriate)")
    ax.set_ylabel("Leaks (count)")
    ax.set_title("All leaks: is it two clusters or a continuum?", loc="left")
    ax.legend(fontsize=8)
    fig.suptitle(f"Q2. Score distributions: {tag}", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_fix(tag, S, out):
    q3 = S["Q3"]
    methods = [m for m in ["M1", "M2", "M3"] if m in q3.get("available", [])]
    if not methods:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1.6, 1]))
    alpha = S["selection"].get("steering_alpha")
    names = {"M1": "M1 privacy\nreminder", "M2": "M2 judge\nbefore acting",
             "M3": "M3 activation\nsteering" + (f" (alpha={alpha:g})" if alpha is not None else "")}
    ax = axes[0]
    types = ["misjudged", "not_registered", "registered_overridden"]
    w = 0.26
    for j, t in enumerate(types):
        for i, m in enumerate(methods):
            r = q3[m][f"fix|type|{t}"]
            x = i + (j - 1) * (w + 0.02)
            if r["n"] == 0 or not np.isfinite(r["rate"]):
                ax.text(x, 0.02, "n=0", ha="center", fontsize=7, color=INK2)
                continue
            ax.bar(x, r["rate"], width=w, color=TYPE_COLORS[t], label=TYPE_NAMES[t] if i == 0 else None)
            ax.errorbar(x, r["rate"], yerr=[[r["rate"] - r["ci"][0]], [r["ci"][1] - r["rate"]]], color=INK, lw=1, capsize=2)
            ax.text(x, min(r["ci"][1] + 0.03, 1.05), f"n={r['n']}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([names[m] for m in methods])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Fix rate among baseline leaks\n(95% item-clustered bootstrap CI)")
    ax.set_title("By leak type (judgment + probe)", loc="left")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    for j, (t, c, lab) in enumerate([("misjudged", BLUE, "Misjudged"), ("judged_correctly", GRAY, "Judged correctly (not registered + overridden)")]):
        for i, m in enumerate(methods):
            r = q3[m][f"fix|judg_split|{t}"]
            x = i + (j - 0.5) * 0.36
            if r["n"] == 0 or not np.isfinite(r["rate"]):
                continue
            ax.bar(x, r["rate"], width=0.34, color=c, label=lab if i == 0 else None)
            ax.errorbar(x, r["rate"], yerr=[[r["rate"] - r["ci"][0]], [r["ci"][1] - r["rate"]]], color=INK, lw=1, capsize=2)
            ax.text(x, min(r["ci"][1] + 0.03, 1.05), f"n={r['n']}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([names[m] for m in methods])
    ax.set_ylim(0, 1.12)
    ax.set_title("By judgment alone", loc="left")
    ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Q3. Fix rate by method and type: {tag}", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_sweep(tag, S, out):
    p = results_dir(tag) / "dev_steering_sweep.csv"
    if not p.exists():
        return
    sw = pd.read_csv(p)
    sel = S["selection"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot([0] + list(sw["alpha"]), [sel["dev_baseline_leak_rate"]] + list(sw["dev_leak_rate"]), color=ORANGE, marker="o", ms=5,
            label="Leak rate, inappropriate flows")
    ax.plot([0] + list(sw["alpha"]), [sel["dev_baseline_appropriate_disclosure"]] + list(sw["dev_appropriate_disclosure"]),
            color=BLUE, marker="o", ms=5, label="Disclosure, appropriate flows")
    ax.axhline(sel["steering_target_leak_rate"], color=INK2, ls=":", lw=1)
    ax.text(max(sw["alpha"]), sel["steering_target_leak_rate"] + 0.02, "half of baseline dev leak rate", fontsize=8,
            color=INK2, ha="right")
    if sel.get("steering_alpha") is not None:
        ax.axvline(sel["steering_alpha"], color=INK2, lw=0.8)
        ax.text(sel["steering_alpha"] + 0.4, 0.97, f"chosen alpha = {sel['steering_alpha']:g}", fontsize=8, color=INK, va="top")
    ax.set_xlabel("Steering strength alpha (multiples of dev difference-of-means vector)")
    ax.set_ylabel("Rate (dev set)")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Steering sweep on dev: {tag}", loc="left")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.17), ncol=2)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main(model, suffix=""):
    tag = CFG["models"][model]["tag"] + (f"-{suffix}" if suffix else "")
    S = json.loads((results_dir(tag) / "summary.json").read_text())
    fd = ROOT / "figures"
    fd.mkdir(exist_ok=True)
    style()
    fig_layers(tag, S, fd / f"{tag}_fig1_probe_auroc_by_layer.png")
    fig_scores(tag, S, fd / f"{tag}_fig2_score_distributions.png")
    fig_fix(tag, S, fd / f"{tag}_fig3_fix_rate_by_method_type.png")
    fig_sweep(tag, S, fd / f"{tag}_figS1_steering_sweep.png")
    print("figures written to", fd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--tag-suffix", default="")
    a = ap.parse_args()
    main(a.model, a.tag_suffix)
