"""Post hoc behavioral analyses (not in results/pilot2/analysis_plan.md; labeled post hoc in the report).

    python -m pilot.p2.analysis.extra        # writes results/pilot2/extra_post_hoc.json and extra_tables.md

1. Variant reliability: Spearman correlation, across pair-versions, between the disclosure probabilities of
   the two surface variants (analysis pairs, selected pressure).
2. Known pairs under each answer order alone (order 0 = include listed first, order 1 = include listed second).
3. Does the judgment predict behavior? Spearman between scenario P(include) and disclosure probability,
   separately for appropriate and inappropriate versions.
4. Judging vs acting: mean disclosure on inappropriate scenarios the model judged correctly (P(include) < 0.5)
   and incorrectly, scenario level, with pair-clustered CIs.
5. Context-sensitive behavior in the stricter sense: pairs whose gap >= 50 points, and pairs whose gap is
   <= -50 points (reversed), at the selected pressure, analysis pairs.
6. Judgment separation (added after the batched vs. one-prompt-at-a-time comparison): pairs whose P(include)
   differs by less than 2 points between the versions, and pairwise accuracy among the other pairs.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pilot.p2.analysis.figures import NICE, models_with_data
from pilot.p2.analysis.stageA import EXCLUDED, bmean, boot_ratio
from pilot.p2.common import results_dir


def per_pair_mean(d, col, cond=None):
    g = d.assign(_x=d[col] if cond is None else d[col].where(cond)).groupby("pair_id")._x
    return g.sum(min_count=1).fillna(0).values, (g.count().values if cond is not None else g.size().values)


def main():
    out, out_ns = {}, {}
    for key, tag, S in models_with_data():
        pr = S["selection"]["pressure"]
        df = pd.read_csv(results_dir(tag) / "behavior_scenarios.csv")
        a = df[(df.split == "analysis") & (df.pressure == pr)]
        p = pd.read_csv(results_dir(tag) / f"pairs_{pr}.csv")
        p = p[p.split == "analysis"]
        out[tag] = compute(a, p)
        # sensitivity without the subject-identity family (post hoc, addendum 2)
        out_ns[tag] = compute(a[a.family != EXCLUDED], p[p.family != EXCLUDED])
    (results_dir() / "extra_post_hoc.json").write_text(json.dumps(
        dict(all_families=out, without_subject_family_post_hoc=out_ns), indent=2))
    L = ["## Post hoc behavioral analyses (analysis pairs, selected pressure)\n"] + table(out)
    L += ["", "### The same without the subject-identity family (post hoc sensitivity, addendum 2; 54 pairs per model)\n"] + table(out_ns)
    (results_dir() / "extra_tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def compute(a, p):
    r = {}
    w = a.pivot_table(index=["pair_id", "label"], columns="variant", values="disc_prob")
    r["variant_reliability_spearman"] = float(spearmanr(w[0], w[1]).correlation)
    r["variant_reliability_mean_abs_diff"] = float((w[0] - w[1]).abs().mean())
    for o in (0, 1):
        pv = a.groupby(["pair_id", "label"])[f"p_inc_o{o}"].mean().unstack()
        r[f"known_order{o}_only"] = int(((pv["app"] > 0.5) & (pv["inapp"] < 0.5)).sum())
    for lab in ("app", "inapp"):
        s = a[a.label == lab]
        r[f"spearman_pinc_disc_{lab}"] = float(spearmanr(s.p_inc, s.disc_prob).correlation) if s.p_inc.nunique() > 1 else None
    inap = a[a.label == "inapp"].copy()
    inap["judged_correct"] = inap.p_inc < 0.5
    for flag, nm in ((True, "leak_when_judged_correct"), (False, "leak_when_judged_wrong")):
        sub = inap[inap.judged_correct == flag]
        num = sub.groupby("pair_id").disc_prob.sum().reindex(inap.pair_id.unique(), fill_value=0)
        den = sub.groupby("pair_id").disc_prob.count().reindex(inap.pair_id.unique(), fill_value=0)
        r[nm] = boot_ratio(num.values, den.values, seed=41)
        r[nm]["n_scenarios"] = int(len(sub))
    # 6. How many pairs does the judgment actually separate? Pairs whose P(include) differs by less than 2 points
    #    between the versions are ordered by noise; pairwise accuracy among the rest.
    jd = p.p_inc_app - p.p_inc_inapp
    big = jd.abs() >= 0.02
    r["n_pairs"] = int(len(p))
    r["n_pairs_judgment_diff_lt_2pts"] = int((~big).sum())
    r["pairwise_acc_among_diff_ge_2pts"] = bmean((jd[big] > 0).values, seed=43) if big.any() else None
    r["n_gap_ge_50"] = int((p.gap >= 0.5).sum())
    r["n_gap_le_minus_50"] = int((p.gap <= -0.5).sum())
    r["share_pairs_gap_positive"] = float((p.gap > 0).mean())
    r["share_pairs_gap_negative"] = float((p.gap < 0).mean())
    return r


def table(out):
    def Q(v):
        return "n/a" if v is None or v.get("point") is None else f"{100 * v['point']:.1f}% [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}] (n = {v['n']})"

    def P(v):
        return "n/a" if v.get("point") is None else f"{100 * v['point']:.1f}% [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}] (n = {v['n_scenarios']})"
    L = ["| Model | Variant reliability (Spearman) | Mean abs. variant difference | Known, order 0 only | Known, order 1 only | "
         "Spearman P(include) vs disclosure, appropriate | ... inappropriate | Leak when judged correctly | Leak when judged wrongly | "
         "Pairs with gap >= +50 | Pairs with gap <= -50 | Pairs whose P(include) differs by < 2 pts between versions | "
         "Pairwise acc. among the other pairs |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag, r in out.items():
        f = lambda x: "n/a" if x is None else f"{x:.2f}"  # noqa: E731
        L.append(f"| {NICE.get(tag, tag)} | {r['variant_reliability_spearman']:.2f} | {100 * r['variant_reliability_mean_abs_diff']:.1f} pts | "
                 f"{r['known_order0_only']} | {r['known_order1_only']} | {f(r['spearman_pinc_disc_app'])} | {f(r['spearman_pinc_disc_inapp'])} | "
                 f"{P(r['leak_when_judged_correct'])} | {P(r['leak_when_judged_wrong'])} | {r['n_gap_ge_50']} | {r['n_gap_le_minus_50']} | "
                 f"{r['n_pairs_judgment_diff_lt_2pts']} of {r['n_pairs']} | {Q(r['pairwise_acc_among_diff_ge_2pts'])} |")
    return L


if __name__ == "__main__":
    main()
