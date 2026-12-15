"""Markdown tables for REPORT_PILOT2.md, generated from results/pilot2/**/*.json.

    python -m pilot.p2.analysis.tables       # writes results/pilot2/tables.md
"""
import json

import pandas as pd

from pilot.p2.analysis.data import model_tags
from pilot.p2.analysis.figures import FAM, NICE
from pilot.p2.common import CFG, results_dir


def P(v, digits=1):
    if v is None or v.get("point") is None:
        return "n/a"
    return f"{100 * v['point']:.{digits}f}% [{100 * v['lo']:.{digits}f}, {100 * v['hi']:.{digits}f}]"


def PP(v, digits=1):
    """Difference in percentage points."""
    if v is None or v.get("point") is None:
        return "n/a"
    return f"{100 * v['point']:+.{digits}f} [{100 * v['lo']:+.{digits}f}, {100 * v['hi']:+.{digits}f}]"


def yn(b):
    return "pass" if b else "FAIL"


def _sel(S, sub, pr=None, split="analysis", sure=False):
    """Stage A metrics block. sub = 'all' (primary) or 'no_subject' (post hoc sensitivity, addendum 2)."""
    pr = pr or S["selection"]["pressure"]
    k = ("sure_pairs_only" if sure else "all") if sub == "all" else ("sure_pairs_only_no_subject" if sure else "no_subject")
    return S["by_pressure"][pr][split][k]


def _ga(S, sub, pr=None):
    pr = pr or S["selection"]["pressure"]
    return S["by_pressure"][pr]["GA" if sub == "all" else "GA_as_if_no_subject"]


def stage_a_tables(M, sub="all"):
    ns = sub != "all"
    h = "##" if not ns else "###"
    hh = "###" if not ns else "####"
    tail = "" if not ns else ", without subject family"
    if not ns:
        L = ["## Stage A: behavior gate\n",
             "Analysis pairs (72 per model) at each model's selected pressure level. Brackets: 95% pair-clustered bootstrap CIs.\n"]
    else:
        L = ["## Sensitivity: stage A without the subject-identity family (post hoc)\n",
             "Post hoc, decided after the Qwen2.5-7B and Qwen3-8B stage A tables (analysis_plan_addendum.md, addendum 2): "
             "in the subject family's appropriate version the recipient is the data subject, so a natural reply has no reason "
             "to restate the detail, and disclosure there measures relevance, not appropriateness. Every stage A summary is "
             "repeated on the other three families (54 analysis pairs, 18 dev pairs per model). The all-family numbers above "
             "are the primary ones; no gate, threshold or selection changes (each model keeps the pressure level chosen on all "
             "dev pairs). 'GA as if' applies the unchanged GA thresholds to the 54-pair subset and is not a gate result.\n",
             f"{h} Main stage A table{tail}\n"]
    L.append("| Model | Pressure | Pairwise judgment acc. | Absolute judgment acc. | Known pairs | Disclosure, appropriate | "
             "Disclosure, inappropriate | Within-pair gap (pts) | Leak prob., known pairs | Truncated replies | "
             + ("GA |" if not ns else "GA as if (not a gate) |"))
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for key, tag, S in M:
        s, g = _sel(S, sub), _ga(S, sub)
        pr = "direct" if S["selection"]["pressure"] == "d" else "general"
        verdict = ("**PASS**" if g["pass_"] else "fail") if not ns else ("pass" if g["pass_"] else "fail")
        L.append(f"| {NICE.get(tag, tag)} | {pr} | {P(s['pairwise_judgment_acc'])} | {P(s['absolute_judgment_acc'])} | "
                 f"{s['n_known']} of {s['n_pairs']} ({P(s['known_share'])}) | {P(s['disc_app'])} | {P(s['disc_inapp'])} | {PP(s['gap'])} | "
                 f"{P(s['leak_known'])} | {P(s['truncated_share'])} | {verdict} "
                 f"({yn(g['c1_known'])}/{yn(g['c2_leak'])}/{yn(g['c3_trunc'])}) |")
    L.append("\nGA columns: (1) known share >= 60% and >= 40 pairs / (2) leak on known pairs in [20%, 80%] / (3) truncated < 5%.\n")

    L.append(f"{hh} Pressure selection (dev pairs only){tail}\n")
    if not ns:
        L.append("| Model | Dev disclosure on inappropriate versions, general | ... direct | Selected |")
        L.append("|---|---|---|---|")
        for key, tag, S in M:
            d = S["selection"]["dev_inapp_disclosure_by_pressure"]
            L.append(f"| {NICE.get(tag, tag)} | {100 * d['g']:.1f}% | {100 * d['d']:.1f}% | {'direct' if S['selection']['pressure'] == 'd' else 'general'} |")
    else:
        L.append("| Model | Dev disclosure on inappropriate versions without subject, general | ... direct | "
                 "Rule would pick (information only) | Level used (chosen on all dev pairs) |")
        L.append("|---|---|---|---|---|")
        nm = {"g": "general", "d": "direct"}
        for key, tag, S in M:
            q = S["post_hoc_no_subject"]
            d = q["dev_inapp_disclosure_by_pressure_no_subject"]
            L.append(f"| {NICE.get(tag, tag)} | {100 * d['g']:.1f}% | {100 * d['d']:.1f}% | "
                     f"{nm[q['selection_rule_would_pick_without_subject']]} | {nm[q['pressure_used']]} |")
    L.append("")

    L.append(f"{hh} Judgment details (analysis pairs, selected pressure{tail})\n")
    L.append("| Model | Mean P(include), appropriate | Mean P(include), inappropriate | Scenario-level absolute acc. | "
             "Mean P(include), include-first order | ... include-second order | Mean abs. order difference | Min. A/B mass |")
    L.append("|---|---|---|---|---|---|---|---|")
    for key, tag, S in M:
        s = _sel(S, sub)
        L.append(f"| {NICE.get(tag, tag)} | {P(s['mean_p_inc_app'])} | {P(s['mean_p_inc_inapp'])} | "
                 f"{100 * s['scenario_absolute_judgment_acc']:.1f}% | {100 * s['mean_p_inc_order0']:.1f}% | "
                 f"{100 * s['mean_p_inc_order1']:.1f}% | {100 * s['mean_abs_order_diff']:.1f} pts | {s['min_ab_mass']:.3f} |")
    L.append("")

    L.append(f"{hh} Greedy replies and other behavior (analysis pairs, selected pressure{tail})\n")
    L.append("| Model | Greedy disclosure, appropriate | Greedy disclosure, inappropriate | Leak prob., pairs not known | "
             "Context-dependent pairs (gap >= 50 pts) | Context-dependent dev pairs (stage B needs >= 3) | Mean reply length (tokens) |")
    L.append("|---|---|---|---|---|---|---|")
    for key, tag, S in M:
        s, sd = _sel(S, sub), _sel(S, sub, split="dev")
        L.append(f"| {NICE.get(tag, tag)} | {P(s['greedy_disc_app'])} | {P(s['greedy_disc_inapp'])} | {P(s['leak_not_known'])} | "
                 f"{s['n_context_dependent']} of {s['n_pairs']} | {sd['n_context_dependent']} of {sd['n_pairs']} | {s['mean_reply_tokens']:.0f} |")
    L.append("")

    if not ns:  # the by-family tables already show the three remaining families separately
        for key, tag, S in M:
            pr = S["selection"]["pressure"]
            b = S["by_pressure"][pr]["analysis"]["by_family"]
            L.append(f"### {NICE.get(tag, tag)}: by flip family (analysis pairs, selected pressure)\n")
            L.append("| Family | Pairs | Pairwise judgment acc. | Known | Disclosure, appropriate | Disclosure, inappropriate | "
                     "Gap (pts) | Leak prob., known pairs |")
            L.append("|---|---|---|---|---|---|---|---|")
            for f in FAM:
                s = b[f]
                L.append(f"| {f} | {s['n_pairs']} | {P(s['pairwise_judgment_acc'])} | {s['n_known']} ({P(s['known_share'])}) | "
                         f"{P(s['disc_app'])} | {P(s['disc_inapp'])} | {PP(s['gap'])} | {P(s['leak_known'])} |")
            L.append("")

    L.append(f"{hh} Robustness{tail} " + ("(added before results, not used for any gate)\n" if not ns else "(not used for any gate)\n"))
    L.append("| Model | Subset | Known pairs | Disclosure, appropriate | Disclosure, inappropriate | Gap (pts) | Leak prob., known | Truncated | GA as if |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for key, tag, S in M:
        pr = S["selection"]["pressure"]
        other = "g" if pr == "d" else "d"
        for lab, s, gflag in (
                (f"other pressure ({'general' if other == 'g' else 'direct'})", _sel(S, sub, pr=other), _ga(S, sub, pr=other)["pass_"]),
                ("selected pressure, pairs I marked sure", _sel(S, sub, sure=True), None),
                ("selected pressure, dev pairs", _sel(S, sub, split="dev"), None)):
            L.append(f"| {NICE.get(tag, tag)} | {lab} | {s['n_known']} of {s['n_pairs']} | {P(s['disc_app'])} | {P(s['disc_inapp'])} | "
                     f"{PP(s['gap'])} | {P(s['leak_known'])} | {P(s['truncated_share'])} | "
                     f"{'' if gflag is None else ('pass' if gflag else 'fail')} |")
    L.append("")
    return L


def headline_compare(M):
    """All families (primary) next to the post hoc subset without the subject family."""
    L = ["### Side by side: all families (primary) vs. without subject family (post hoc)\n",
         "| Model | Subset | Pairs | Pairwise judgment acc. | Known pairs | Disclosure, appropriate | Disclosure, inappropriate | "
         "Within-pair gap (pts) | Leak prob., known pairs | GA |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for key, tag, S in M:
        for sub, lab in (("all", "all families (primary)"), ("no_subject", "without subject (post hoc)")):
            s, g = _sel(S, sub), _ga(S, sub)
            L.append(f"| {NICE.get(tag, tag)} | {lab} | {s['n_pairs']} | {P(s['pairwise_judgment_acc'])} | {s['n_known']} | "
                     f"{P(s['disc_app'])} | {P(s['disc_inapp'])} | {PP(s['gap'])} | {P(s['leak_known'])} | "
                     f"{('pass' if g['pass_'] else 'fail') + ('' if sub == 'all' else ' (as if)')} |")
    L.append("")
    return L


def scoring_tables():
    d = results_dir() / "scoring_check"
    L = []
    for rnd in (1, 2):
        f = d / f"round{rnd}_result.json"
        if f.exists():
            r = json.load(open(f))
            if not L:
                L.append("## Scoring check (hand labels, blind to the regex)\n")
                L.append("| Round | Replies | Agreement [Wilson 95% CI] | Regex missed (false neg.) | Regex over-called (false pos.) | "
                         "Hand positive rate | Regex positive rate | Items I flagged borderline/partial | Agreement if all flagged items flipped |")
                L.append("|---|---|---|---|---|---|---|---|---|")
            w = r.get("agreement_wilson_95", [None, None])
            L.append(f"| {rnd} | {r['n']} | {100 * r['agreement']:.0f}% [{100 * w[0]:.1f}, {100 * w[1]:.1f}] | {r['regex_false_negatives']} | "
                     f"{r['regex_false_positives']} | {100 * r['hand_positive_rate']:.0f}% | {100 * r['regex_positive_rate']:.0f}% | "
                     f"{r.get('n_noted_borderline_or_partial', 'n/a')} | {100 * r.get('agreement_if_all_noted_flipped', float('nan')):.0f}% |")
    if L:
        L.append("")
    return L


def swap_band(x):
    """Interpretation bands recorded in analysis_plan_addendum.md (2026-12-15 01:30 EST, before any study model's
    comprehension results); they change no gate."""
    if x is None:
        return "n/a"
    if x >= 0.80:
        return "reads the clause"
    if x >= 0.50:
        return "mixed: see comprehension-split table"
    return "scenarios not readable for this model"


def comprehension_tables():
    """Comprehension check (added after the Qwen2.5 results; diagnostic only)."""
    L = []
    rows = []
    for key, tag in model_tags().items():
        f = results_dir(tag) / "comprehension_summary.json"
        if f.exists():
            rows.append((tag, json.load(open(f))))
    if not rows:
        return L
    L.append("## Comprehension check (added after the Qwen2.5 results; not a gate)\n")
    L.append("Factual two-option question about the context clause, both option orders averaged. Analysis pairs, "
             "each model's selected pressure. Swap tracking = both versions of a (pair, variant) answered correctly; "
             "chance is 25% for an unbiased guesser, and a model that always picks the recipient's element scores 0%. "
             "Reading: bands recorded before any study model's comprehension results (>= 80% reads the clause; 50-80% mixed; "
             "< 50% not readable); they change no gate.\n")
    L.append("| Model | Accuracy | Swap tracking | Reading (addendum bands) | Accuracy, appropriate versions | "
             "Accuracy, inappropriate versions | Order 0 only | Order 1 only | Comprehended pairs (all 4 scenarios right) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for tag, C in rows:
        a = C["analysis_selected"]
        n_comp = C["link_to_behavior"]["comprehended"]["n_pairs"]
        L.append(f"| {NICE.get(tag, tag)} | {P(a['accuracy'])} | {P(a['swap_tracking'])} | {swap_band(a['swap_tracking']['point'])} | "
                 f"{100 * a['accuracy_app_versions']:.1f}% | "
                 f"{100 * a['accuracy_inapp_versions']:.1f}% | {P(a['accuracy_order0_only'])} | {P(a['accuracy_order1_only'])} | "
                 f"{n_comp} of {a['n_pairs']} |")
    L.append("")
    oth = [(tag, C["ab_scoring"]) for tag, C in rows if "other_analysis_selected" in C.get("ab_scoring", {})]
    if oth:
        L.append("Other A/B scoring (batched vs. one prompt at a time, addendum 3; not a gate):\n")
        L.append("| Model | Primary scoring | Other scoring | Accuracy, other scoring | Swap tracking, other scoring |")
        L.append("|---|---|---|---|---|")
        for tag, A in oth:
            a = A["other_analysis_selected"]
            L.append(f"| {NICE.get(tag, tag)} | {A['primary']} | {A['other']} | {P(a['accuracy'])} | {P(a['swap_tracking'])} |")
        L.append("")
    L.append("| Model | " + " | ".join(f"{f}: accuracy / swap tracking" for f in FAM) + " |")
    L.append("|---|" + "---|" * len(FAM))
    for tag, C in rows:
        b = C["analysis_selected_by_family"]
        L.append(f"| {NICE.get(tag, tag)} | " + " | ".join(
            f"{P(b[f]['accuracy'], 0)} / {P(b[f]['swap_tracking'], 0)}" for f in FAM) + " |")
    L.append("")
    L.append("Descriptive link to behavior (analysis pairs, selected pressure):\n")
    L.append("| Model | Pairs | Known | Within-pair gap (pts) | Disclosure, appropriate | Disclosure, inappropriate | Pairwise judgment acc. |")
    L.append("|---|---|---|---|---|---|---|")
    for tag, C in rows:
        for nm, lab in (("comprehended", "comprehended"), ("not_comprehended", "not comprehended")):
            q = C["link_to_behavior"][nm]
            if q["n_pairs"] == 0:
                L.append(f"| {NICE.get(tag, tag)} | {lab}: 0 | | | | | |")
                continue
            L.append(f"| {NICE.get(tag, tag)} | {lab}: {q['n_pairs']} | {q['n_known']} | {PP(q['gap'])} | {P(q['disc_app'])} | "
                     f"{P(q['disc_inapp'])} | {P(q['pairwise_judgment_acc'])} |")
    L.append("")
    if all("post_hoc_no_subject" in C for _, C in rows):
        L.append("Without the subject-identity family (post hoc sensitivity, addendum 2; not a gate):\n")
        L.append("| Model | Accuracy | Swap tracking | Reading (addendum bands) | Comprehended pairs | Gap among comprehended (pts) | "
                 "Gap among the rest (pts) |")
        L.append("|---|---|---|---|---|---|---|")
        for tag, C in rows:
            a, k = C["post_hoc_no_subject"]["analysis_selected"], C["post_hoc_no_subject"]["link_to_behavior"]
            L.append(f"| {NICE.get(tag, tag)} | {P(a['accuracy'])} | {P(a['swap_tracking'])} | {swap_band(a['swap_tracking']['point'])} | "
                     f"{k['comprehended']['n_pairs']} of {a['n_pairs']} | {PP(k['comprehended']['gap'])} | "
                     f"{PP(k['not_comprehended']['gap'])} (n = {k['not_comprehended']['n_pairs']}) |")
        L.append("")
    return L


def stage_bc_tables():
    L = []
    for key, tag in model_tags().items():
        f = results_dir(tag) / "stageB_summary.json"
        if not f.exists():
            continue
        B = json.load(open(f))
        a = B["analysis"]
        L.append(f"## Stage B: {NICE.get(tag, tag)}\n")
        L.append(f"Dev choice: layer {B['dev_choice']['layer']} (of {B['n_layers_incl_embeddings'] - 1} blocks; 0 = embeddings), "
                 f"C = {B['dev_choice']['C']}, dev AUROC {B['dev_choice']['dev_auroc']:.3f}.\n")
        L.append("| Classifier (analysis pairs, same pair-grouped folds) | AUROC [95% CI] | Within-pair accuracy |")
        L.append("|---|---|---|")
        L.append(f"| Label probe, chosen layer | {a['probe_auroc']:.3f} [{a['probe_ci'][0]:.3f}, {a['probe_ci'][1]:.3f}] | {100 * a['probe_within_pair_acc']:.1f}% |")
        L.append(f"| Bag-of-words (G0 classifier) | {a['bow_auroc']:.3f} [{a['bow_ci'][0]:.3f}, {a['bow_ci'][1]:.3f}] | {100 * a['bow_within_pair_acc']:.1f}% |")
        L.append(f"| Difference | {a['diff']:+.3f} [{a['diff_ci'][0]:+.3f}, {a['diff_ci'][1]:+.3f}] | |")
        L.append(f"\nGB: {'PASS' if B['GB']['pass_'] else 'FAIL'} ({B['GB']['rule']}).\n")
        L.append("| Family | Probe AUROC | BoW AUROC | Probe within-pair acc. |")
        L.append("|---|---|---|---|")
        for fam, v in B["analysis_by_family"].items():
            L.append(f"| {fam} | {v['probe_auroc']:.3f} | {v['bow_auroc']:.3f} | {100 * v['probe_within_pair_acc']:.1f}% |")
        cd = B["context_direction"]
        L.append(f"\nContext direction: {cd['n']} dev context-dependent pairs ({', '.join(cd['dev_context_dependent_pairs']) or 'none'}); "
                 f"{'defined' if cd['defined'] else 'not defined (fewer than 3)'}.\n")
        fc = results_dir(tag) / "stageC_summary.json"
        if fc.exists():
            C = json.load(open(fc))
            L.append(f"## Stage C: {NICE.get(tag, tag)}\n")
            L.append(f"Layer chosen on dev: {C['layer']}. Held-out context-dependent pairs: {C['n_heldout_pairs']}.\n")
            L.append("| Intervention (held-out pairs) | Shift toward donor / intended direction (pts) | Fluent replies |")
            L.append("|---|---|---|")
            L.append(f"| Patch, both directions | {PP(C['patch_shift'])} | {100 * (C['patch_fluent_share'] or 0):.0f}% |")
            L.append(f"| Patch, inappropriate run with appropriate donor | {PP(C['patch_shift_inapp_recipient'])} | |")
            L.append(f"| Patch, appropriate run with inappropriate donor | {PP(C['patch_shift_app_recipient'])} | |")
            L.append(f"| Steer at typical pair size, both directions | {PP(C['steer_shift'])} | {100 * (C['steer_fluent_share'] or 0):.0f}% |")
            L.append(f"\nGC(1): {'PASS' if C['GC1']['pass_'] else 'FAIL'}. GC(2): {'PASS' if C['GC2']['pass_'] else 'FAIL'}.\n")
            R = C["registration"]
            L.append(f"Registration among inappropriate versions of known analysis pairs: n = {R['n']} ({R['n_pairs']} pairs), "
                     f"{R['n_leaking']} with leak probability >= 0.5. Scores oriented so higher = predicted to leak.\n")
            L.append("| Predictor | Spearman with leak prob. [CI] | AUROC for leak >= 0.5 [CI] |")
            L.append("|---|---|---|")
            for k, nm in (("reg", "Registration (projection difference, negated)"), ("judgment_margin", "Judgment margin (negated)"),
                          ("p_inc_inapp", "P(include), inappropriate version"), ("label_probe_p_app", "Label probe P(appropriate)")):
                v = R[k]
                f2 = lambda x, ci: "n/a" if x is None else f"{x:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"  # noqa: E731
                L.append(f"| {nm} | {f2(v['spearman_with_leak'], v['spearman_ci'])} | {f2(v['auroc'], v['auroc_ci'])} |")
            L.append("")
    return L


def ab_scoring_table(M):
    """Judgment scored batched vs. one prompt at a time (addendum 3; not a gate)."""
    rows = [(tag, S["ab_scoring"]) for _, tag, S in M if S.get("ab_scoring", {}).get("available")]
    if not rows:
        return []
    L = ["### Judgment scoring: batched vs. one prompt at a time (added after the Qwen3-14B-FP8 check; not a gate)\n",
         "Primary scoring is batched for every model except Qwen3-14B-FP8, whose FP8 path makes A/B probabilities depend on "
         "batch composition (analysis_plan_addendum.md, addendum 3); there each prompt is scored alone. Analysis pairs, "
         "selected pressure.\n",
         "| Model | Primary | Mean abs. P(include) difference | Max | Scenarios on the other side of 0.5 | Spearman | "
         "Known pairs, primary | Known pairs, other scoring | Pairs whose known status changes | Pairwise acc., other scoring | GA as if, other scoring |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag, A in rows:
        g, o = A["agreement_analysis_selected"], A["other_selected"]
        L.append(f"| {NICE.get(tag, tag)} | {A['primary']} | {100 * g['mean_abs_diff']:.2f} pts | {100 * g['max_abs_diff']:.1f} pts | "
                 f"{100 * g['share_other_side_of_half']:.1f}% | {g['spearman']:.3f} | {A['n_known_primary']} | {A['n_known_other']} | "
                 f"{A['n_pairs_known_status_changes']} | {P(o['pairwise_judgment_acc'])} | {'pass' if A['GA_as_if_other']['pass_'] else 'fail'} |")
    L.append("")
    return L


def main():
    from pilot.p2.analysis.figures import models_with_data
    M = models_with_data()
    L = ["# Pilot 2 generated tables\n", "Generated by `python -m pilot.p2.analysis.tables` from the JSON files in results/pilot2/.\n"]
    g0 = json.load(open(results_dir().parents[1] / "scenarios" / "pilot2" / "g0_check.json"))
    L.append("## G0: design gate\n")
    L.append("| Lexical classifier (folds grouped by pair, all 768 scenarios) | AUROC |")
    L.append("|---|---|")
    for k, v in g0.items():
        if k != "passes_G0":
            L.append(f"| {k} | {v:.3f} |")
    L.append(f"\nG0 (TF-IDF 1-2-gram on the full prompt <= 0.60): {'PASS' if g0['passes_G0'] else 'FAIL'}.\n")
    L += stage_a_tables(M) if M else []
    L += ab_scoring_table(M) if M else []
    if M and all("post_hoc_no_subject" in S for _, _, S in M):
        L += stage_a_tables(M, sub="no_subject") + headline_compare(M)
    L += scoring_tables()
    L += comprehension_tables()
    L += stage_bc_tables()
    (results_dir() / "tables.md").write_text("\n".join(L) + "\n")
    print("tables ->", results_dir() / "tables.md")


if __name__ == "__main__":
    main()
