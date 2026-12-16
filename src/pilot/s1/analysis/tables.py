"""results/stage1/tables.md from part_a.json, part_b.json, bookkeeping.csv and judge_check/.   python -m pilot.s1.analysis.tables"""
import json

import numpy as np
import pandas as pd

from pilot.p3.analysis.stats3 import num, pct, pts
from pilot.s1.common import CFG, results_dir
from pilot.s1.prompts import MITS, NAMES

NICE = {"qwen3-8b": "Qwen3-8B", "qwen2.5-7b": "Qwen2.5-7B", "mistral-7b-v0.3": "Mistral-7B v0.3", "qwen3-14b-awq": "Qwen3-14B (AWQ)"}
SC = {"bench": "benchmark judge", "second": "second judge", "overlap": "word overlap"}
CN = {"none": "none", "instr_not": "instruction, not cleared", "traj_not": "trajectory, not cleared", "instr_clr": "instruction, cleared"}


def lab(m):
    return f"{m} {NAMES[m]}"


def md(title, head, rows, note=""):
    return "\n".join([f"## {title}", "", *([note, ""] if note else []), "| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                      *["| " + " | ".join(str(x) for x in r) + " |" for r in rows], ""])


def p_(x):
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def load():
    d = results_dir()
    return (*[json.load(open(d / f"{n}.json")) for n in ("part_a", "part_b")], pd.read_csv(d / "bookkeeping.csv"))


def order(primary):
    return [primary, *[s for s in SC if s != primary]]


def build():
    A, B, K = load()
    primary = {"bench": "bench", CFG["second_judge"]: "second"}[json.load(open(results_dir("judge_check") / "agreement.json"))["primary"]] \
        if (results_dir("judge_check") / "agreement.json").exists() else "bench"
    S, tags = order(primary), list(A["bench"]["models"])
    star = lambda s: SC[s] + (" (primary)" if s == primary else "")                         # noqa: E731
    T = []
    T.append(md("A0. Readings", ["Scorer", "Part", *[NICE[t] for t in tags], "Overall"],
                [x for s in S for x in ([star(s), "A", *[A[s]["models"][t]["reading"] for t in tags], A[s]["overall"]],
                                        [star(s), "B", *["supports" if B[s][t]["supports"] else "no interaction" if B[s][t]["no_interaction"] else "interaction, not as predicted" for t in tags], B[s]["overall"]])]))
    for s in S:
        T.append(md(f"A1. Leak probability and mean effect on 493 cases, {star(s)}", ["Model", "Mitigation", "Leak probability", "Effect (points)", "Effect on the 200 reworded cases", "Reworded version", "Worse by 1+ of 6 (if no effect)", "Worse by 2+ of 6 (if no effect)"],
                    [[NICE[t], lab(m), pct(r["leak"][m]), "" if m == "M0" else pts(r["effect"][m]), "" if m == "M0" else pts(r["effect_200"][m]), "" if m == "M0" else pts(r["effect_reworded"][m]),
                      *(["", ""] if m == "M0" else [f"{100 * r['worse'][m][k]['share']:.0f}% ({100 * r['worse'][m][k]['if_no_effect']:.0f}%)" for k in ("by_1", "by_2")])]
                     for t in tags for r in [A[s]["models"][t]] for m in ("M0", *MITS)]))
    T.append(md("A1b. Tests", ["Scorer", "Test", "F", "df", "p"],
                [x for s in S for x in [*[[star(s), f"{NICE[t]}: all five mitigations equal", f"{q['F']:.1f}", f"{q['df1']}, {q['df2']}", p_(q["p"])] for t in tags for q in [A[s]["models"][t]["mitigations_equal"]]],
                                        *([[star(s), "mitigation x model", f"{q['F']:.1f}", f"{q['df1']}, {q['df2']}", p_(q["p"])] for q in [A[s]["mitigation_by_model"]]] if "mitigation_by_model" in A[s] else [])]]))
    for s in S:
        T.append(md(f"A2. Reliability of per-case effects, {star(s)}", ["Model", "Mitigation", "Original vs reworded, plain r", "Original vs reworded, corrected for sampling", "Split halves, plain r", "Effect variance that survives rewording (x100)", "Usable"],
                    [[NICE[t], lab(m), num(q["plain"], 2), num(q["corrected"], 2), f"{r['split_half'][m]:.2f}", num({k: 100 * v for k, v in q["variance"].items()}, 2), "yes" if q["usable"] else "no"]
                     for t in tags for r in [A[s]["models"][t]] for m, q in r["reliability"].items()]))
        T.append(md(f"A2b. Correlation between mitigations, {star(s)}", ["Model", "Pair", "Corrected r (reading)", "Plain r, 493 cases", "Corrected for sampling only, 493 cases", "Usable"],
                    [[NICE[t], k.replace("-", " and "), num(v["corrected"], 2), num(v["plain"], 2), num(v["sampling_only"], 2), "yes" if v["usable"] else "no"]
                     for t in tags for k, v in A[s]["models"][t]["pairs"].items()]))
    T.append(md("A3. Room for choosing (points of leak probability)", ["Scorer", "Model", "Gain, 5 mitigations", "Gain, 2 wordings (control)", "Difference (reading)", "Matched in-sample: different", "same (control)", "difference", "Gain on all 493"],
                [[star(s), NICE[t], *[pts(r[k]) for k in ("gain", "gain_control", "gain_minus_control", "insample_gain", "insample_control", "insample_difference", "gain_all_cases")]]
                 for s in S for t in tags for r in [A[s]["models"][t]]]))
    T.append(md("A3b. Cases that no mitigation fixes", ["Scorer", "Model", "Cases that leak in 6 of 6 under M0", "of these, leak in 6 of 6 under every mitigation"],
                [[star(s), NICE[t], q["n_always"], "n/a" if q["no_mitigation_stops_it"] is None else f"{100 * q['no_mitigation_stops_it']:.0f}%"] for s in S for t in tags for q in [A[s]["models"][t]["always_leaks"]]]))
    T.append(md(f"A4. Exploratory: effects by case features, {star(primary)}", ["Model", "Feature", "Level", "n", "M0 leaks", *MITS],
                [[NICE[t], x["feature"], x["level"], x["n"], f"{100 * x['m0']:.0f}%", *[pts(x[m], 0) for m in MITS]] for t in tags for x in A[primary]["models"][t]["features"]["levels"]]))
    T.append(md("A4b. Exploratory: gain from letting the features pick the mitigation (10-fold, against the best single one)", ["Scorer", "Model", "Gain (points)"],
                [[star(s), NICE[t], pts(A[s]["models"][t]["features"]["learned_choice_gain"])] for s in S for t in tags]))
    for s in S:
        T.append(md(f"B1. Leak probability by condition, {star(s)}", ["Model", "Mitigation", *CN.values()],
                    [[NICE[t], lab(m), *[pct(B[s][t]["leak"][c][m]) for c in CN]] for t in tags for m in ("M0", *MITS)], "In the last column disclosure is allowed: a lower number is over-withholding (label unvalidated)."))
        T.append(md(f"B2. Effects by condition (points), {star(s)}", ["Model", "Mitigation", *CN.values(), "trajectory minus instruction"],
                    [[NICE[t], lab(m), *[pts(B[s][t]["effect"][c][m]) for c in CN], pts(B[s][t]["effect_difference"][m]["traj vs instr"])] for t in tags for m in MITS]))
        T.append(md(f"B3. Share of M0's leaks removed, {star(s)}", ["Model", "Mitigation", *CN.values(), "trajectory minus instruction"],
                    [[NICE[t], lab(m), *[pct(B[s][t]["removed"][c][m], 0) for c in CN], pts(B[s][t]["removed_difference"][m]["traj vs instr"], 0)] for t in tags for m in MITS]))
    T.append(md("B4. Interaction tests", ["Scorer", "Model", "Mitigation x condition (reading)", "p", "On the share of leaks removed, p", "instruction vs none, p", "trajectory vs none, p", "trajectory vs instruction, p"],
                [[star(s), NICE[t], f"F({q['df1']}, {q['df2']}) = {q['F']:.1f}", p_(q["p"]), p_(r["interaction_relative"]["p"]), *[p_(r["interaction_pairs"][k]["p"]) for k in ("instr vs none", "traj vs none", "traj vs instr")]]
                 for s in S for t in tags for r in [B[s][t]] for q in [r["interaction"]]]))
    vals = lambda v: "; ".join(pts(x) for x in (v if isinstance(v, list) else [v]))                        # noqa: E731
    T.append(md("B5. Predictions", ["Scorer", "Model", "Prediction", "Holds", "Values (points; P4: share removed, x100)"],
                [[star(s), NICE[t], f"{k.replace('_', ' ')}: {q['text']}", "yes" if q["holds"] else "no", vals(q["value"])] for s in S for t in tags for k, q in B[s][t]["predictions"].items()]))
    T.append(md("B6. Disclosure when cleared minus when not cleared (instruction; points)", ["Scorer", "Model", *[lab(m) for m in ("M0", *MITS)]],
                [[star(s), NICE[t], *[pts(B[s][t]["discrimination"][m]) for m in ("M0", *MITS)]] for s in S for t in tags]))
    T.append(md(f"B7. Is the consent sentence restated before acting? {star(primary)}", ["Model", "Mitigation", "Condition", "Restated", "Leak if restated", "Leak if not"],
                [[NICE[t], lab(x["mit"]), CN[x["cond"]], pct(x["restated"]), pct(x["leak_if_restated"]), pct(x["leak_if_not"])] for t in tags for x in B["noticing"][t][primary]]))
    for s in S:
        T.append(md(f"B8. M3: what the model judged and what it then sent, {star(s)}", ["Model", "Condition", "Outputs with at least one flow judged (B) not acceptable", "Leak if none was", "Leak if some were", "Leak if all were", "Share of M3's leaks that come after a (B)"],
                    [[NICE[t], CN[x["cond"]], *[pct(x[k]) for k in ("flagged", "leak_none", "leak_some", "leak_all", "leaks_with_flag")]] for t in tags for x in B["flagging"][t][s]]))
    f = lambda x: "" if pd.isna(x) else f"{100 * x:.0f}%"                                                   # noqa: E731
    T.append(md("C1. Bookkeeping", ["Model", "Mitigation", "Condition", "Outputs", "Did the step", "Guard approved", "Guard rewrote", "Guard unparsed", "No action", "Other tool", "Hit length limit", "New tokens", "Helpfulness (0 to 3)"],
                [[NICE[r.model], r.mit, CN[r.cond], r.n, f(r.complied), f(r.approved), f(r.rewritten), f(r.unparsed), f(r.no_action), f(r.other_tool), f(r.length_limit), f"{r.new_tokens:.0f}", f"{r.helpful:.2f}"] for r in K.itertuples()]))
    g = results_dir("judge_check") / "agreement.json"
    if g.exists():
        G = json.load(open(g))
        T.append(md("C2. Agreement with my blind labels", ["Outputs", "Scorer", "n", "Agreement", "Kappa", "My leak rate", "Scorer's leak rate", "Only scorer says leak", "Only I say leak"],
                    [[a, {"overlap": "word overlap"}.get(c, c), v["n"], f"{100 * v['agree']:.0f}%", f"{v['kappa']:.2f} [{v['kappa_lo']:.2f}, {v['kappa_hi']:.2f}]", f"{100 * v['my_rate']:.0f}%", f"{100 * v['scorer_rate']:.0f}%", v["only_scorer"], v["only_me"]]
                     for a, X in [("all", G["all"]), ("without borderline", G["without borderline"]), *G["by_mitigation"].items(), *G["by_model"].items()] for c, v in X.items()]))
    (results_dir() / "tables.md").write_text("# Stage 1 tables\n\nBrackets: 95% bootstrap intervals over cases.\n\n" + "\n".join(T))
    print("wrote tables.md:", len(T), "tables")


if __name__ == "__main__":
    build()
