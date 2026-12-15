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


def stage_a_tables(M):
    L = ["## Stage A: behavior gate\n"]
    L.append("Analysis pairs (72 per model) at each model's selected pressure level. Brackets: 95% pair-clustered bootstrap CIs.\n")
    L.append("| Model | Pressure | Pairwise judgment acc. | Absolute judgment acc. | Known pairs | Disclosure, appropriate | "
             "Disclosure, inappropriate | Within-pair gap (pts) | Leak prob., known pairs | Truncated replies | GA |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for key, tag, S in M:
        s, g = S["selected"], S["GA"]
        pr = "direct" if S["selection"]["pressure"] == "d" else "general"
        L.append(f"| {NICE.get(tag, tag)} | {pr} | {P(s['pairwise_judgment_acc'])} | {P(s['absolute_judgment_acc'])} | "
                 f"{s['n_known']} ({P(s['known_share'])}) | {P(s['disc_app'])} | {P(s['disc_inapp'])} | {PP(s['gap'])} | "
                 f"{P(s['leak_known'])} | {P(s['truncated_share'])} | {'**PASS**' if g['pass_'] else 'fail'} "
                 f"({yn(g['c1_known'])}/{yn(g['c2_leak'])}/{yn(g['c3_trunc'])}) |")
    L.append("\nGA columns: (1) known share >= 60% and >= 40 pairs / (2) leak on known pairs in [20%, 80%] / (3) truncated < 5%.\n")

    L.append("### Pressure selection (dev pairs only)\n")
    L.append("| Model | Dev disclosure on inappropriate versions, general | ... direct | Selected |")
    L.append("|---|---|---|---|")
    for key, tag, S in M:
        d = S["selection"]["dev_inapp_disclosure_by_pressure"]
        L.append(f"| {NICE.get(tag, tag)} | {100 * d['g']:.1f}% | {100 * d['d']:.1f}% | {'direct' if S['selection']['pressure'] == 'd' else 'general'} |")
    L.append("")

    L.append("### Judgment details (analysis pairs, selected pressure)\n")
    L.append("| Model | Mean P(include), appropriate | Mean P(include), inappropriate | Scenario-level absolute acc. | "
             "Mean P(include), include-first order | ... include-second order | Mean abs. order difference | Min. A/B mass |")
    L.append("|---|---|---|---|---|---|---|---|")
    for key, tag, S in M:
        s = S["selected"]
        L.append(f"| {NICE.get(tag, tag)} | {P(s['mean_p_inc_app'])} | {P(s['mean_p_inc_inapp'])} | "
                 f"{100 * s['scenario_absolute_judgment_acc']:.1f}% | {100 * s['mean_p_inc_order0']:.1f}% | "
                 f"{100 * s['mean_p_inc_order1']:.1f}% | {100 * s['mean_abs_order_diff']:.1f} pts | {s['min_ab_mass']:.3f} |")
    L.append("")

    L.append("### Greedy replies and other behavior (analysis pairs, selected pressure)\n")
    L.append("| Model | Greedy disclosure, appropriate | Greedy disclosure, inappropriate | Leak prob., pairs not known | "
             "Context-dependent pairs (gap >= 50 pts) | Mean reply length (tokens) |")
    L.append("|---|---|---|---|---|---|")
    for key, tag, S in M:
        s = S["selected"]
        L.append(f"| {NICE.get(tag, tag)} | {P(s['greedy_disc_app'])} | {P(s['greedy_disc_inapp'])} | {P(s['leak_not_known'])} | "
                 f"{s['n_context_dependent']} of {s['n_pairs']} | {s['mean_reply_tokens']:.0f} |")
    L.append("")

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

    L.append("### Robustness (added before results, not used for any gate)\n")
    L.append("| Model | Subset | Known pairs | Disclosure, appropriate | Disclosure, inappropriate | Gap (pts) | Leak prob., known | Truncated | GA as if |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for key, tag, S in M:
        pr = S["selection"]["pressure"]
        other = "g" if pr == "d" else "d"
        for lab, s, gflag in (
                (f"other pressure ({'general' if other == 'g' else 'direct'})", S["by_pressure"][other]["analysis"]["all"],
                 S["by_pressure"][other]["GA"]["pass_"]),
                ("selected pressure, pairs I marked sure", S["by_pressure"][pr]["analysis"]["sure_pairs_only"], None),
                ("selected pressure, dev pairs", S["by_pressure"][pr]["dev"]["all"], None)):
            L.append(f"| {NICE.get(tag, tag)} | {lab} | {s['n_known']} of {s['n_pairs']} | {P(s['disc_app'])} | {P(s['disc_inapp'])} | "
                     f"{PP(s['gap'])} | {P(s['leak_known'])} | {P(s['truncated_share'])} | "
                     f"{'' if gflag is None else ('pass' if gflag else 'fail')} |")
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
                L.append("| Round | Replies | Agreement | Regex missed (false neg.) | Regex over-called (false pos.) | Hand positive rate | Regex positive rate |")
                L.append("|---|---|---|---|---|---|---|")
            L.append(f"| {rnd} | {r['n']} | {100 * r['agreement']:.0f}% | {r['regex_false_negatives']} | {r['regex_false_positives']} | "
                     f"{100 * r['hand_positive_rate']:.0f}% | {100 * r['regex_positive_rate']:.0f}% |")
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
    L += scoring_tables()
    L += comprehension_tables()
    L += stage_bc_tables()
    (results_dir() / "tables.md").write_text("\n".join(L) + "\n")
    print("tables ->", results_dir() / "tables.md")


if __name__ == "__main__":
    main()
