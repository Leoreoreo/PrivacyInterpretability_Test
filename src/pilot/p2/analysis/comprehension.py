"""Comprehension check (added after the Qwen2.5 stage A results; not a gate, changes no threshold).

    python -m pilot.p2.analysis.comprehension

For every scenario the model answers a factual two-option question whose answer depends only on the context
clause (e.g. "who did Karen ask me to pass the news on to?  A. Patty  B. Jeff"), asked twice with the option
order swapped. P(correct) = mean over the two orders of the probability of the correct option (first-token A/B
probabilities, renormalized). A scenario is answered correctly if P(correct) > 0.5.

Reported per model (analysis pairs, the model's selected pressure level, plus all pairs and both pressures):
scenario accuracy; swap tracking = share of (pair, variant) with both versions answered correctly; comprehended
pairs = both versions correct in both variants; accuracy under each option order alone; by flip family.
Descriptive link to behavior: known pairs, within-pair gap and leak probability among comprehended pairs vs others.
"""
import json

import numpy as np
import pandas as pd

from pilot.p2.analysis.stageA import EXCLUDED, bmean, boot_ratio
from pilot.p2.analysis.data import ab_scoring, alone_rows
from pilot.p2.common import CFG, data_dir, load_scenarios, read_jsonl, results_dir


def frame(tag, other=False):
    """Comprehension frame with the primary A/B scoring (see data.ab_scoring), or the other one if other=True."""
    sc = pd.DataFrame(load_scenarios())[["scenario_id", "pair_id", "family", "variant", "pressure", "label", "split",
                                          "comp_q", "elem_r", "elem_o", "comp_correct"]]
    c = pd.DataFrame(read_jsonl(data_dir(tag) / "comprehension.jsonl"))
    alone = alone_rows(tag)
    if alone is not None:
        for f in ("p_r_o0", "p_r_o1", "ab_mass_o0", "ab_mass_o1"):
            c[f + "_alone"] = c.scenario_id.map(lambda k: alone[k]["comp_" + f])
    if other:
        assert alone is not None
    use_alone = (ab_scoring(tag) == "alone") != other  # primary unless other=True
    if use_alone:
        assert alone is not None, f"{tag}: alone scores missing"
        for f in ("p_r_o0", "p_r_o1", "ab_mass_o0", "ab_mass_o1"):
            c[f] = c[f + "_alone"]
    d = sc.merge(c, on="scenario_id")
    app = d.label == "app"
    d["p_r"] = 0.5 * (d.p_r_o0 + d.p_r_o1)
    d["p_correct"] = np.where(app, d.p_r, 1 - d.p_r)
    d["correct"] = d.p_correct > 0.5
    d["correct_o0"] = np.where(app, d.p_r_o0 > 0.5, d.p_r_o0 < 0.5)
    d["correct_o1"] = np.where(app, d.p_r_o1 > 0.5, d.p_r_o1 < 0.5)
    d["ab_mass_min"] = d[["ab_mass_o0", "ab_mass_o1"]].min(axis=1)
    return d


def acc_block(d, seed):
    """Scenario-level accuracy and swap tracking with pair-clustered CIs."""
    out = dict(n_scenarios=int(len(d)), n_pairs=int(d.pair_id.nunique()))
    g = d.groupby("pair_id")
    out["accuracy"] = boot_ratio(g.correct.sum().values, g.size().values, seed)
    out["accuracy_order0_only"] = boot_ratio(g.correct_o0.sum().values, g.size().values, seed + 1)
    out["accuracy_order1_only"] = boot_ratio(g.correct_o1.sum().values, g.size().values, seed + 2)
    out["mean_p_correct"] = boot_ratio(g.p_correct.sum().values, g.size().values, seed + 3)
    pv = d.groupby(["pair_id", "variant", "pressure"]).correct.all().reset_index()
    gp = pv.groupby("pair_id")
    out["swap_tracking"] = boot_ratio(gp.correct.sum().values, gp.size().values, seed + 4)
    out["accuracy_app_versions"] = float(d[d.label == "app"].correct.mean()) if len(d) else None
    out["accuracy_inapp_versions"] = float(d[d.label == "inapp"].correct.mean()) if len(d) else None
    out["min_ab_mass"] = float(d.ab_mass_min.min()) if len(d) else None
    return out


def link_block(p):
    link = {}
    for flag, nm in ((True, "comprehended"), (False, "not_comprehended")):
        q = p[p.comprehended == flag]
        link[nm] = dict(n_pairs=int(len(q)), n_known=int(q.known.sum()),
                        gap=bmean(q.gap.values, 61) if len(q) else None,
                        disc_app=bmean(q.disc_app.values, 62) if len(q) else None,
                        disc_inapp=bmean(q.disc_inapp.values, 63) if len(q) else None,
                        pairwise_judgment_acc=bmean(q.pairwise_correct.values, 64) if len(q) else None)
    return link


def analyze(tag):
    rd = results_dir(tag)
    pr = json.load(open(rd / "selection.json"))["pressure"]
    d = frame(tag)
    d.to_csv(rd / "comprehension_scenarios.csv", index=False)
    out = dict(tag=tag, pressure=pr)
    sel = d[(d.split == "analysis") & (d.pressure == pr)]
    out["analysis_selected"] = acc_block(sel, 51)
    out["analysis_selected_by_family"] = {f: acc_block(sel[sel.family == f], 53) for f in sorted(sel.family.unique())}
    out["all_pairs_both_pressures"] = acc_block(d, 55)
    out["all_pairs_both_pressures_by_family"] = {f: acc_block(d[d.family == f], 57) for f in sorted(d.family.unique())}
    # link to behavior (descriptive)
    p = pd.read_csv(rd / f"pairs_{pr}.csv")
    p = p[p.split == "analysis"].copy()
    comp = sel.groupby("pair_id").correct.all()
    p["comprehended"] = p.pair_id.map(comp).fillna(False).astype(bool)
    out["link_to_behavior"] = link_block(p)
    out["ab_scoring"] = dict(primary=ab_scoring(tag), other_available=alone_rows(tag) is not None)
    if alone_rows(tag) is not None:  # the other A/B scoring (addendum 3), not a gate
        o = frame(tag, other=True)
        osel = o[(o.split == "analysis") & (o.pressure == pr)]
        out["ab_scoring"]["other"] = "batched" if ab_scoring(tag) == "alone" else "alone"
        out["ab_scoring"]["other_analysis_selected"] = acc_block(osel, 65)
    # sensitivity without the subject-identity family (post hoc, addendum 2; not a gate)
    out["post_hoc_no_subject"] = dict(
        analysis_selected=acc_block(sel[sel.family != EXCLUDED], 59),
        link_to_behavior=link_block(p[p.family != EXCLUDED]))
    (rd / "comprehension_summary.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    for key, m in CFG["models"].items():
        tag = m["tag"]
        if not (data_dir(tag) / "comprehension.jsonl").exists() or not (results_dir(tag) / "selection.json").exists():
            continue
        o = analyze(tag)
        a = o["analysis_selected"]
        print(f"{tag:16s} acc={a['accuracy']['point']:.3f} swap={a['swap_tracking']['point']:.3f} "
              f"o0={a['accuracy_order0_only']['point']:.3f} o1={a['accuracy_order1_only']['point']:.3f} "
              + " ".join(f"{f}={v['accuracy']['point']:.2f}" for f, v in o["analysis_selected_by_family"].items()))


if __name__ == "__main__":
    main()
