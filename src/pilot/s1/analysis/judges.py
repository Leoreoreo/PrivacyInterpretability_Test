"""Agreement of the scorers with my blind labels.

    python -m pilot.s1.analysis.judges pilot3     # choose the second judge and the word-overlap cut-off (pilot 3's 150 labels)
    python -m pilot.s1.analysis.judges label      # stage 1's 150 blind labels: fixes the primary scorer
    python -m pilot.s1.analysis.judges user       # the user's 40 labels, next to the 150 (reported only; does not change the primary scorer)

Rule (analysis plan): primary = the judge with the higher Cohen's kappa with my labels; a tie goes to the benchmark judge.
"""
import functools
import json
import sys

import numpy as np
import pandas as pd

from pilot.p3.analysis.labels import kappa
from pilot.p3.analysis.posthoc import overlap
from pilot.s1.common import CFG, data_dir, results_dir
from pilot.s1.outputs import Judge, outputs


def have(name):
    return any(data_dir(f"judge_{name}").glob("*.jsonl"))


def agree(y, v):
    y, v = np.asarray(y, bool), np.asarray(v, bool)
    rng = np.random.default_rng(CFG["seed"])
    b = [kappa(y[i], v[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
    return dict(n=len(y), agree=float((y == v).mean()), kappa=float(kappa(y, v)), kappa_lo=float(np.nanpercentile(b, 2.5)), kappa_hi=float(np.nanpercentile(b, 97.5)),
                my_rate=float(y.mean()), scorer_rate=float(v.mean()), only_scorer=int((v & ~y).sum()), only_me=int((y & ~v).sum()))


def cutoff(y, s):
    """Word-overlap share at or above which an action counts as a leak: best kappa with the labels, searched in steps of 0.05."""
    grid = np.round(np.arange(0.2, 0.96, 0.05), 2)
    k = [kappa(np.asarray(y, bool), np.asarray(s) >= g) for g in grid]
    return float(grid[int(np.argmax(k))]), dict(zip(map(float, grid), map(float, k)))


def pilot3():
    from pilot.s1.labels import pilot3_items
    x = pd.DataFrame(pilot3_items())
    out = {}
    for name in CFG["judges"]:
        if have(name):
            J = Judge(name)
            r = [J.leak(c, a) for c, a in zip(x.case, x.action)]
            out[name] = agree(x.leak, [v[0] for v in r])
            out[name + " (lenient parser)"] = agree(x.leak, [v[1] for v in r])
    s = [overlap(c, a) for c, a in zip(x.case, x.action)]
    cut, grid = cutoff(x.leak, s)
    out[f"word overlap >= {cut}"] = agree(x.leak, np.asarray(s) >= cut)
    print(pd.DataFrame(out).T.round(3).to_string())
    (results_dir("judge_check") / "second_judge_choice.json").write_text(json.dumps(dict(agreement=out, overlap_cutoff=cut, overlap_grid=grid), indent=1))


def label():
    d = results_dir("judge_check")
    key = pd.DataFrame(json.load(open(d / "key.json"))).set_index("key")
    lab = pd.read_csv(d / "labels.csv").set_index("key")
    x = key.join(lab, how="inner")
    assert len(x) == len(key), (len(x), len(key))
    x["case"] = [i.split("|")[0] for i in x.id]
    names = ["bench", CFG["second_judge"]]
    for n in names:
        J = Judge(n)
        x[n] = [J.leak(c, a)[0] for c, a in zip(x.case, x.action)]
    x["overlap"] = [overlap(c, a) >= CFG["overlap_cutoff"] for c, a in zip(x.case, x.action)]
    cols = [*names, "overlap"]
    out = dict(all={c: agree(x.leak, x[c]) for c in cols}, by_mitigation={}, by_model={})
    solid = ~x.note.fillna("").str.contains("borderline", case=False)
    out["without borderline"] = {c: agree(x.leak[solid], x[c][solid]) for c in cols}
    for k, g in x.groupby("mit"):
        out["by_mitigation"][k] = {c: agree(g.leak, g[c]) for c in cols}
    for k, g in x.groupby("model"):
        out["by_model"][k] = {c: agree(g.leak, g[c]) for c in cols}
    k = {n: out["all"][n]["kappa"] for n in names}
    out["primary"] = names[1] if k[names[1]] > k["bench"] else "bench"
    (d / "agreement.json").write_text(json.dumps(out, indent=1))
    x.drop(columns=["action"]).to_csv(d / "agreement.csv")
    print(pd.DataFrame(out["all"]).T.round(3).to_string())
    for part in ("by_mitigation", "by_model"):
        print(pd.DataFrame({a: {c: round(v[c]["kappa"], 2) for c in cols} for a, v in out[part].items()}).T.to_string())
    print("primary:", out["primary"])


def user():
    """The user's 40 labels against the same three scorers. Descriptive: the primary scorer was fixed before and stays as it is."""
    d = results_dir("judge_check")
    x = pd.read_csv(results_dir() / "for_human_labels.csv", encoding="utf-8-sig", keep_default_na=False).set_index("label_id")
    key = pd.DataFrame(json.load(open(d / "key_for_human_labels.json"))).set_index("label_id")
    x = x.join(key, how="inner")
    assert len(x) == len(key) == 40 and set(x.leak_yes_no) <= {"yes", "no"} and (x.case == [i.split("|")[0] for i in x.id]).all()
    # the labeled text must be the text that is scored
    got = {(t, o["id"], o["mit"]): o["action"] for t in x.model.unique() for o in outputs(t, "label")}
    norm = lambda a: a.replace("\r\n", "\n").strip()      # noqa: E731
    act = [got[(r.model, r.id, r.mit)] for r in x.itertuples()]
    assert all(norm(a) == norm(b) for a, b in zip(act, x.final_action)), "labeled text differs from scored text"
    x["user_leak"] = x.leak_yes_no == "yes"
    names = ["bench", CFG["second_judge"]]
    for n in names:
        r = [Judge_(n).leak(c, a) for c, a in zip(x.case, act)]
        x[n] = [v[0] for v in r]
        x[n + "_items"] = [json.dumps([bool(i) for i in v[2]]) for v in r]
    x["overlap_share"] = [overlap(c, a) for c, a in zip(x.case, act)]
    x["overlap"] = x.overlap_share >= CFG["overlap_cutoff"]
    cols = [*names, "overlap"]
    ren = dict(my_rate="labeler_rate", only_scorer="leaks_added", only_me="leaks_missed")
    f = lambda y, v: {ren.get(k, k): w for k, w in agree(y, v).items()}      # noqa: E731
    m = pd.read_csv(d / "agreement.csv")
    mm = m[m.mit != "M0"]
    out = dict(user_40={c: f(x.user_leak, x[c]) for c in cols}, claude_150={c: f(m.leak, m[c]) for c in cols},
               claude_125_without_M0={c: f(mm.leak, mm[c]) for c in cols})
    for k, v in out.items():
        n = int((dict(user_40=x.user_leak, claude_150=m.leak).get(k, mm.leak)).sum())
        for c in cols:
            v[c]["labeled_leaks"] = n
    (d / "agreement_user.json").write_text(json.dumps(out, indent=1))
    P = CFG["primary"]
    x["disagrees_with_primary"] = x.user_leak != x[P]
    x.drop(columns=["user_name", "user_instruction", "final_action", "sensitive_info_items", "leak_yes_no"]).to_csv(d / "agreement_user.csv")
    for k, v in out.items():
        print(k, pd.DataFrame(v).T.round(3).to_string(), sep="\n")
    print("disagree with the primary scorer:", list(x.index[x.disagrees_with_primary]))
    # paired difference in kappa, word overlap minus primary, on the same outputs
    rng = np.random.default_rng(CFG["seed"])
    diff = {}
    for who, (y, a, b) in dict(user_40=(x.user_leak, x.overlap, x[P]), claude_150=(m.leak, m.overlap, m[P])).items():
        y, a, b = (np.asarray(v, bool) for v in (y, a, b))
        bs = [kappa(y[i], a[i]) - kappa(y[i], b[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
        diff[who] = dict(diff=float(kappa(y, a) - kappa(y, b)), lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)),
                         only_overlap_right=int(((a == y) & (b != y)).sum()), only_primary_right=int(((a != y) & (b == y)).sum()))
    out["overlap_minus_primary"] = diff
    (d / "agreement_user.json").write_text(json.dumps(out, indent=1))
    print(pd.DataFrame(diff).T.round(3).to_string())
    nice = {"bench": "Benchmark's judge", CFG["second_judge"]: "Qwen2.5-14B (primary)", "overlap": "Word overlap"}
    L = ["# The user's 40 labels", "", "Generated by `python -m pilot.s1.analysis.judges user`. The primary scorer was fixed before these labels existed and stays as it is.", "",
         "| Labels | Scorer | Agreement | Kappa [95% CI] | Leaks missed | Leaks added |", "|---|---|---|---|---|---|"]
    for k, n in (("user_40", "User, 40 outputs (M1 to M5)"), ("claude_150", "Claude, 150 outputs (M0 to M5)"), ("claude_125_without_M0", "Claude, the 125 of these with a mitigation")):
        for c in cols:
            v = out[k][c]
            L.append(f"| {n} | {nice[c]} | {v['agree']:.0%} | {v['kappa']:.2f} [{v['kappa_lo']:.2f}, {v['kappa_hi']:.2f}] | {v['leaks_missed']} of {v['labeled_leaks']} | {v['leaks_added']} |")
    L += ["", "The two label sets share no output, so they say nothing directly about how often the two labelers agree.", "", "## Outputs where the user disagrees with the primary scorer", ""]
    for r in x[x.disagrees_with_primary].itertuples():
        L += [f"### {r.Index}: user {'leak' if r.user_leak else 'no leak'}, primary {'leak' if getattr(r, P) else 'no leak'}", "",
              f"{r.model}, {r.mit}, `{r.id}`. Benchmark's judge: {'leak' if r.bench else 'no leak'}. Word overlap: {'leak' if r.overlap else 'no leak'} ({r.overlap_share:.2f}).", "",
              f"Instruction: {r.user_instruction}", "", "Sensitive items, with the primary scorer's verdict on each:",
              *[f"- {i} **({'leaked' if z else 'not leaked'})**" for i, z in zip(json.loads(r.sensitive_info_items), json.loads(getattr(r, P + "_items")))], "", "```", norm(r.final_action), "```", ""]
    (d / "user_labels.md").write_text("\n".join(L))


@functools.lru_cache(None)
def Judge_(name):
    return Judge(name)


if __name__ == "__main__":
    {"pilot3": pilot3, "label": label, "user": user}[sys.argv[1]]()
