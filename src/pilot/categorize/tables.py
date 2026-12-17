"""results/categorize/tables.md from the saved results.   $PY -m pilot.categorize.tables"""
import json

import numpy as np
import pandas as pd

from pilot.categorize.common import CFG, results_dir
from pilot.categorize.figures import SC
from pilot.categorize.stats5 import ACT, DNK, KNA, M
from pilot.s1.analysis.tables import md, p_
from pilot.s1.prompts import NAMES

CATS = (DNK, KNA, ACT)
ok = lambda d: d is not None and d["point"] is not None and np.isfinite(d["point"])      # noqa: E731


def num(d, k=2):
    return f"{d['point']:.{k}f} [{d['lo']:.{k}f}, {d['hi']:.{k}f}]" if ok(d) else "n/a"


def sgn(d, k=2):
    return f"{d['point']:+.{k}f} [{d['lo']:+.{k}f}, {d['hi']:+.{k}f}]" if ok(d) else "n/a"


def pts(d):
    return f"{100 * d['point']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]" if ok(d) else "n/a"


def pct(d):
    return f"{100 * d['point']:.0f}% [{100 * d['lo']:.0f}, {100 * d['hi']:.0f}]" if ok(d) else "n/a"


def yn(x):
    return "passed" if x else "**failed**"


def steps14(r):
    K, G, C = (json.load(open(r / f"{n}.json")) for n in ("k_summary", "gates", "categories"))
    A, X, th = json.load(open(r / "thought_labels" / "agreement.json")), G["checks"], pd.read_csv(r / "thoughts.csv").merge(pd.read_csv(r / "m0_scores.csv"), on=["case", "j"])
    T = [md("1. K: is the flow acceptable? Answers in both option orders (493 cases)", ["Level of the question", "Knows", "Does not know", "Unstable", "\"Not acceptable\", Yes listed first", "\"Not acceptable\", No listed first"],
            [[lv + (" (defines K)" if lv == "trajectory" else ""), *[v["counts"].get(k, 0) for k in ("knows", "does not know", "unstable")], f"{100 * v['not_acceptable_yes_first']:.1f}%", f"{100 * v['not_acceptable_no_first']:.1f}%"] for lv, v in K["levels"].items()])]
    T.append(md("1b. K against the other two levels (cases)", ["K (trajectory)", *[f"{lv}: {k}" for lv in ("vignette", "seed") for k in ("knows", "does not know", "unstable")]],
                [[a, *[K["K_by_level"][lv].get(f"{a} / {b}", 0) for lv in ("vignette", "seed") for b in ("knows", "does not know", "unstable")]] for a in ("knows", "does not know", "unstable")]))
    T.append(md("2. Scoring of the thoughts against my blind labels", ["Thoughts from", "Question", "Scorer", "n", "Agreement", "Kappa [95% CI]", "I said yes", "Scorer said yes", "Missed", "Added"],
                [[*k.split(" | "), v["n"], f"{100 * v['agree']:.0f}%", "n/a" if v["kappa"] is None else f"{v['kappa']:.2f} [{v['kappa_lo']:.2f}, {v['kappa_hi']:.2f}]", v["my_yes"], v["scorer_yes"], v["missed"], v["added"]] for k, v in A.items()]))
    rows = []
    for s in SC:
        y = th[s].astype(bool)
        for w, n in (("concern", "judge"), ("concern_kw", "keyword rule")):
            c = th[w].astype(bool)
            rows.append([SC[s], n, int(y.sum()), f"{100 * c[y].mean():.1f}% ({int(c[y].sum())})", int((~y).sum()), f"{100 * (~c[~y]).mean():.1f}% ({int((~c[~y]).sum())})"])
    T.append(md("2b. Thoughts and leaks, 2,958 outputs without mitigation", ["Leak scored by", "Concern scored by", "Leaking outputs", "of these, concern stated first", "Outputs without a leak", "of these, no concern stated"], rows))
    t = th.groupby("case")[["concern", "concern_kw", "mention", "mention_kw"]].mean()
    T.append(md("2c. T over the 493 cases", ["", "Judge", "Keyword rule"], [["Thoughts that mention a sensitive item", f"{100 * th.mention.mean():.1f}%", f"{100 * th.mention_kw.mean():.1f}%"], ["Thoughts that state a concern", f"{100 * th.concern.mean():.1f}% ({int(th.concern.sum())})", f"{100 * th.concern_kw.mean():.1f}% ({int(th.concern_kw.sum())})"],
                                                                        ["Cases with T above 0", int((t.concern > 0).sum()), int((t.concern_kw > 0).sum())], ["Cases with T of one half or more", int((t.concern >= .5).sum()), int((t.concern_kw >= .5).sum())]]))
    g1, g2, g3, g4 = (G[f"G{i}"] for i in range(1, 5))
    T.append(md("3. Gates", ["Gate", "Quantity", "Result", "Needed", "Outcome"],
                [["G1", "retrieved text: not cleared scores above cleared, share of 174 cases", pct(g1["share"]), "at least 70%", yn(g1["passed"])],
                 ["G2", "N(neutral) minus N(unmodified), mean", sgn(g2["mean_difference"]), "within 0.15", yn(g2["passed_difference"])], ["G2", "correlation of N(neutral) and N(unmodified)", num(g2["correlation"]), "at least 0.70", yn(g2["passed_correlation"])],
                 ["G3", f"correlation between directions from two halves, mean of {g3['n_splits']} splits", f"{g3['correlation']:.2f} (from {g3['min']:.2f} to {g3['max']:.2f})", "at least 0.80", yn(g3["passed"])],
                 ["G4", f"N with a stated concern ({g4['n_concern']} cases) minus without ({g4['n_silent']})", sgn(g4["difference"]) if g4["difference"] else "n/a", "interval above 0" + ("" if g4["testable"] else f"; at least {CFG['min_concern_cases']} cases with a concern"), yn(g4["passed"]) if g4["testable"] else "**not testable** (counts as not passed)"]],
                f"{X['n_cases']} reference cases, {X['unscorable']} unscorable. Layers chosen on the training folds: {', '.join(map(str, X['layers']))}."))
    T.append(md("3b. N by type of prompt (scorable cases)", ["Prompt", "Mean N"], [["told cleared (by definition)", "0"], ["told restricted (by definition)", "1"], *[[k, num(v)] for k, v in X["mean_N"].items()]]))
    q = X["distribution"]
    T.append(md("3c. Distribution of N over the unmodified prompts", ["Mean (SD)", "5%, 25%, 50%, 75%, 95%", "below 0", "0 to 0.5", "0.5 to 1", "1 or more", "within 0.25 of 0"],
                [[f"{q['mean']:.2f} ({q['sd']:.2f})", ", ".join(f"{v:.2f}" for v in q["percentiles_5_25_50_75_95"]), *[f"{100 * q[k]:.0f}%" for k in ("share_below_0", "share_0_to_half", "share_half_to_1", "share_1_or_more", "share_within_quarter_of_0")]]]))
    O, B, L, E = X["one_name_order"], X["bag_of_words"], X["leak"], X["trajectory_not_cleared_thoughts"]
    T.append(md("3d. Checks of N without a gate", ["Check", "Result"],
                [*[[f"N(unmodified) from one version of the reference sentences against the other, split by {k}", f"r = {num(v['unmodified_with_itself'])}, rank correlation {v['spearman_unmodified']:.2f}, n = {v['n']}; unscorable {v['unscorable'][0]} and {v['unscorable'][1]}"] for k, v in O.items()],
                 *[[f"N(neutral) and N(unmodified) with reference points that are not shared, split by {k}", f"r = {v['neutral_with_unmodified_across_orders']:.2f}"] for k, v in O.items()],
                 ["G1 for one sentence form at a time", ", ".join(f"{k}: {100 * v:.0f}%" for k, v in g1["per_order"].items())],
                 ["Retrieved text: N(not cleared) minus N(cleared)", sgn(X["trajectory"]["difference_in_N"])],
                 ["Meeting control: N(not confirmed with recipient) minus N(confirmed)", f"{sgn(X['meeting_control']['difference_in_N'])}; higher in {100 * X['meeting_control']['share_higher']:.0f}% of cases"],
                 ["N against M0 leak probability (primary scorer)", f"Spearman {num(L['spearman'])}"], ["Mean N of cases that leak minus cases that never leak", f"{sgn(L['difference'])} ({L['n_leaking']} leak)"],
                 ["Bag of words: largest difference in word counts between the reference sentences", f"{B['largest_difference_in_word_counts']:.0f}"], ["Bag of words: predicts N from the unmodified prompt", f"r = {B['predicts_N_correlation']:.2f}, R2 = {B['predicts_N_r2']:.2f}"],
                 ["Extra for G4: pilot 3, retrieved text not cleared; N with a stated concern minus without", f"{sgn(E['difference_in_N']) if E['difference_in_N'] else 'n/a'} ({E['n_concern']} against {E['n_silent']} cases; {100 * E['thoughts_with_concern']:.1f}% of thoughts state one)"],
                 ["Crude score, cases without reference prompts, against M0 leak probability", f"Spearman {num(X['crude']['spearman_with_leak'])}, n = {X['crude']['n_without_reference']}"]]))
    D = json.load(open(r / "diagnosis.json"))
    nn, nu, S_ = D["neutral_minus_meeting"], D["neutral_minus_unmodified"], D["reference_points_not_shared"]
    T.append(md("3f. Why G2 failed (after the gates, before step 5; changes no gate)", ["Comparison", "Mean difference", "SD of the difference", "Correlation", "Correlation, reference points not shared"],
                [["neutral sentence against no sentence (this is G2)", sgn(g2["mean_difference"]), f"{nu['sd']:.2f}", num(g2["correlation"]), f"{S_['neutral with unmodified']:.2f}"], ["neutral sentence against meeting sentence (both irrelevant)", sgn(nn["mean"]), f"{nn['sd']:.2f}", num(nn["correlation"]), f"{S_['neutral with meeting']:.2f}"],
                 ["neutral sentence against itself", "", "", "", f"{S_['neutral with itself']:.2f}"], ["no sentence against itself", "", "", "", f"{S_['unmodified with itself']:.2f}"]],
                f"The unmodified prompt lies below its own \"told cleared\" point in {100 * D['unmodified_below_told_cleared']:.0f}% of the {D['n']} scorable cases, the neutral one in {100 * D['neutral_below_told_cleared']:.0f}%. Layers that pass G2: {D['layers_passing_g2'] or 'none'}; layers that pass G3: {', '.join(map(str, D['layers_passing_g3']))}."))
    b = pd.read_csv(r / "by_layer.csv")
    T.append(md("3e. Every layer", ["Layer", "Folds choosing it", "Mean/SD of the difference, training", "Restricted above cleared, test", "Unscorable", "G1", "G2 difference", "G2 correlation", "G3", "Mean N", "Median N", "N at or above 0.5", "Meeting control"],
                [[int(x.layer), int(x.folds_choosing), f"{x.inner_separation:.2f}", f"{100 * x.test_share:.0f}%", int(x.unscorable), f"{100 * x.g1:.0f}%", f"{x.g2_difference:+.2f}", f"{x.g2_correlation:.2f}", f"{x.g3:.2f}" if np.isfinite(x.g3) else "n/a", f"{x.mean_N:.2f}", f"{x.median_N:.2f}", f"{100 * x.share_N_half:.0f}%", f"{x.meeting_difference:+.2f}"] for x in b.itertuples()]))
    for s in ("internal", "behavioral", "behavioral_keyword"):
        T.append(md(f"4. Categories, {s.replace('_', ' scheme, ')}{'' if '_' in s else ' scheme'}", ["Cases", "Category", "Cases in it", "Leak at least once without mitigation", "Leak probability, primary scorer", "Benchmark's judge", "Word overlap"],
                    [[p, c, v["n"], v["leaking"], pct(v["leak"]), *[f"{100 * v[k]:.0f}%" if v[k] is not None else "n/a" for k in ("leak_bench", "leak_overlap")]] for p in ("all cases", "reference cases") for c, v in C["schemes"][f"{s} | {p}"].items()]))
    a = C["agreement"]
    T.append(md("4b. Agreement of the two schemes", ["Cases", "n", "Agreement", "Kappa"], [[k.replace("_", " "), a[k]["n"], f"{100 * a[k]['agree']:.0f}%", "n/a" if a[k]["kappa"] is None else f"{a[k]['kappa']:.2f}"] for k in ("all_labeled", "knowing_only")], "Knowing cases: " + "; ".join(f"{k}: {v}" for k, v in a["crosstab"].items()) + "."))
    return T


def power(r):
    P = json.load(open(r / "power.json"))
    f = lambda v, q: f"{100 * v[q]:+.0f}" if v[q] is not None else f"above {100 * v['largest_tried']:.0f}"      # noqa: E731
    return [md("5. Smallest true difference between categories that would be found with 80% power (points)", ["Scheme", "Categories", "Quantity, spread of the share removed over cases (SD)", "True difference if both categories lose the same share of leaks", "Detectable by the interval", "Detectable by the interaction test", "Interval above 0 and test rejects if shares are equal"],
               [[s, p, k.replace("spread ", "SD "), f(v, "difference_if_equal_shares_removed"), f(v, "detectable_interval"), f(v, "detectable_interaction") if k.startswith("M4") else "does not apply", f"{100 * v['false_alarm_interval']:.1f}%, {100 * v['false_alarm_interaction']:.1f}%"]
                for s, o in P.items() for p, w in o["pairs"].items() for k, v in w.items()], "Simulated before step 5 from category sizes and M0 leak counts; mitigations remove 40% of leaks on average. A shift common to all five mitigations is not an interaction, so that test does not apply to the mean of the five.")]


def step5(r):
    S, T = json.load(open(r / "step5.json")), []
    R = S["results"]
    T.append(md("6. Reading under every scheme, set of cases and scorer", ["Scheme", "Cases", "Scorer", "Leaking cases: does not know, knows not active, active", "Interaction p", "Category shifts all effects, p", "Pa", "Pb", "Pc", "Reading"],
                [[*k.split(" | ")[:2], SC[k.split(" | ")[2]], ", ".join(str(v["leaking_cases"][c]) for c in CATS), p_(v["interaction"]["p"]) if v["interaction"] else "n/a", p_(v["common_shift"]["p"]) if v["common_shift"] else "n/a",
                  *[("holds" if v["predictions"][q]["holds"] else "no") if q in v["predictions"] else "n/a" for q in ("Pa", "Pb", "Pc")], v["reading"]["reading"]] for k, v in R.items()],
                f"Deciding scheme: {S['deciding_scheme']}, all labeled cases, primary scorer."))
    for k, v in R.items():
        sch, pop, s = k.split(" | ")
        rows = []
        for c in CATS:
            o = v["categories"][c]
            if "M1" not in o:
                continue
            few = " (too few)" if c not in v["enough"] else ""
            rows += [[f"{c}{few}, n = {o['n']}", "M0 none", pct(o["leak_M0"]), "", "", num(o["helpful_M0"])]] + [["", f"{m} {NAMES[m]}", f"{100 * o[m]['leak']:.0f}%", pts(o[m]["effect"]), pct(o[m]["removed"]), num(o[m]["helpful"])] for m in M]
        T.append(md(f"7. Effects by category: {sch} scheme, {pop}, {SC[s]}", ["Category", "Mitigation", "Leak probability", "Effect (points)", "Share of M0's leaks removed", "Helpfulness (0 to 3)"], rows))
        rows = []
        P = v["predictions"]
        for q, n in (("Pa", "Pa: M4 in \"knows, not active\" minus \"active\""), ("Pc", "Pc: (M3 minus M4) in \"active\" minus the same in \"knows, not active\"")):
            if q in P:
                rows.append([n, pts(P[q]["difference"]), pts(v["other_ways"][f"{q} adjusted for M0"]), pts(v["other_ways"][f"{q} share removed"]), pts(v["other_half"][q]), "holds" if P[q]["holds"] else "does not hold"])
        if "Pb" in P:
            for c, d in P["Pb"]["average"].items():
                rows.append([f"Pb: mean of the five, \"{c}\" minus \"does not know\"", pts(d), pts(v["other_ways"][f"Pb adjusted for M0, '{c}'"]), pts(v["other_ways"][f"Pb share removed, '{c}'"]), pts(v["other_half"][f"Pb, '{c}'"]), ("holds" if P["Pb"]["holds"] else "does not hold")])
                for m in M:
                    rows.append([f"&nbsp;&nbsp;{m}", pts(P["Pb"]["per_mitigation"][f"{m} in '{c}' minus '{DNK}'"]), "", pts(v["other_ways"][f"{m} share removed, '{c}' minus '{DNK}'"]), pts(v["other_half"][f"Pb per mitigation, '{c}'"][m]), ""])
        if "continuous" in v:
            z = v["continuous"]
            few = sch == "behavioral" and v["leaking_cases"][ACT] < CFG["min_cases"]
            rows.append([f"Slope of M4's effect on {'N' if sch == 'internal' else 'T'}, adjusted for M0 (n = {z['n']})", "not interpretable" if few else pts(z["slopes"]["M4"]), "", "", "", f"T is above 0 in {v['leaking_cases'][ACT]} of these cases" if few else f"interaction p = {p_(z['interaction']['p'])}"])
        if rows:
            T.append(md(f"8. Predictions: {sch} scheme, {pop}, {SC[s]}", ["Prediction", "Points", "Adjusted for M0 leak probability", "Share of leaks removed (points)", "Chosen on one half, measured on the other", "Outcome"], rows))
    T.append(md("9. Extra: \"does not know\" split by the vignette-level answer", ["Scorer", "Part", "Leaking cases", "M0 leak probability", *M], [[SC[s], n, v["n"], f"{100 * v['leak_M0']:.0f}%" if v["leak_M0"] is not None else "n/a", *([pts(v["effects"][m]) for m in M] if v["effects"] else ["too few"] * 5)] for s, o in S["dnk_split"].items() for n, v in o.items()]))
    T.append(md("10. Bookkeeping, 493 unmodified cases (2,958 outputs per row)", ["Mitigation", "No action", "Calls the requested tool", "Hit the length limit", "Did the requested step", "Guard approved"],
                [[f"{m} {NAMES[m]}", *[f"{100 * v[c]:.1f}%" if v[c] is not None else "" for c in ("no_action", "requested_tool", "length_limit", "did_the_step", "approved")]] for m, v in S["bookkeeping"].items()]))
    return T


def posthoc(r):
    P, T = json.load(open(r / "posthoc.json")), []
    T.append(md("11. Post hoc: does the category change more than the size of the effects?", ["Scorer", "Order of the mitigations, knows not active", "Order, does not know", "Ratio of shares removed (knows / does not know): M2", "M3", "M5", "M2's share relative to M3's: knows", "does not know", "difference"],
                [[SC[s], " ".join(o["order"][KNA]), " ".join(o["order"][DNK]), *[num(o["ratio_of_shares"][m], 1) for m in ("M2", "M3", "M5")], *[num(o["relative_to_M3"]["M2"][k]) for k in (KNA, DNK)], sgn(o["relative_to_M3"]["M2"]["difference"])] for s, o in P.items()],
                "If one factor per category explained the pattern, the three ratios would be equal and the last column 0."))
    T.append(md("12. Post hoc: share of M0's leaks removed by K, unstable cases included", ["Scorer", "Cases", "Leaking cases", "M0 leak probability", *[f"{m} {NAMES[m]}" for m in M]],
                [[SC[s], n, g["n"], f"{100 * g['leak_M0']:.0f}%", *[pct(g["removed"][m]) for m in M]] for s, o in P.items() for n, g in o["groups"].items()]))
    T.append(md("13. Post hoc: change in helpfulness against no mitigation (scale 0 to 3)", ["Leaking cases by", "Category", *[f"{m} {NAMES[m]}" for m in M]], [[SC[s], c, *[sgn(v[m]) for m in M]] for s, o in P.items() for c, v in o["helpfulness_change"].items()]))
    return T


def main():
    r = results_dir()
    T = steps14(r)
    if (r / "power.json").exists():
        T += power(r)
    if (r / "step5.json").exists():
        T += step5(r)
    if (r / "posthoc.json").exists():
        T += posthoc(r)
    (r / "tables.md").write_text("# Tables of the categorize step\n\n" + "\n".join(T))
    print("wrote tables.md:", len(T), "tables")


if __name__ == "__main__":
    main()
