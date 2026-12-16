"""Parts A and B for every finished model and scorer.   python -m pilot.s1.analysis.main

Reads results/stage1/<tag>/per_output.csv.gz (from scores.py), writes results/stage1/part_a.json and part_b.json.
Every interval is a 95% percentile bootstrap over cases. Effects: leak probability under M0 minus under the mitigation (+ = fewer leaks).
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import f as fdist, hypergeom

from pilot.p3.analysis.stats3 import Boot
from pilot.p3.common import ROOT
from pilot.s1.analysis.effects import interaction, part_a_readings, summ, weights
from pilot.s1.common import CFG, MODELS, results_dir
from pilot.s1.prompts import MITS, reworded_cases

NB, SEED = CFG["analysis"]["n_boot"], CFG["seed"]
SCORERS = ("bench", "second", "overlap")
C3 = ("none", "instr_not", "traj_not")


def finished():
    return [t for t in MODELS.values() if (results_dir(t) / "per_output.csv.gz").exists()]


def load(tag):
    return pd.read_csv(results_dir(tag) / "per_output.csv.gz", low_memory=False)


def cube(d, col, cond, mits, cases):
    """{mitigation: [case, sample]} of 0/1 scores."""
    x = d[(d.cond == cond) & d.mit.isin(mits) & d.case.isin(cases)]
    t = x.pivot_table(index=["mit", "case"], columns="j", values=col, aggfunc="first").astype(float)
    assert t.notna().all().all(), "missing outputs"
    return {m: t.loc[m].reindex(cases).values for m in mits}


def made_worse(X0, X):
    """Share of cases that leak more often under the mitigation than under M0 (any, and by at least 2 of 6), next to the share expected
    if the mitigation changed nothing at all: the 12 samples of a case shuffled between the two (hypergeometric)."""
    n = X0.shape[1]
    a, b = X0.sum(1).astype(int), X.sum(1).astype(int)
    k = np.arange(n + 1)
    null = lambda t, d: hypergeom.pmf(k, 2 * n, t, n)[(k - (t - k)) >= d].sum()      # noqa: E731
    return {f"by_{d}": dict(share=float((b - a >= d).mean()), if_no_effect=float(np.mean([null(t, d) for t in a + b]))) for d in (1, 2)}


def feature_tables(d, col, tag, X0, X, cases):
    """Exploratory: mean effect by level of each feature, and whether the features can pick a better mitigation than one for all."""
    from sklearn.linear_model import RidgeCV
    f = pd.read_csv(results_dir(tag) / "per_case.csv").drop_duplicates("case").set_index("case").loc[cases, ["info", "recipient", "channel", "source"]].copy()
    b0 = X0.mean(1)
    f["baseline"] = pd.cut(b0, [-0.01, 0.01, 0.34, 0.67, 0.99, 1.01], labels=["0 of 6", "1-2 of 6", "3-4 of 6", "5 of 6", "6 of 6"]).astype(str)
    pr = probing(tag)
    if pr is not None:
        f["probing answer"] = [pr.get(c, "unparsed") for c in cases]
    E = {m: b0 - X[m].mean(1) for m in MITS}
    out = []
    for c in f:
        for lv, idx in f.reset_index(drop=True).groupby(c).groups.items():
            if len(idx) >= 20:
                B = Boot(cases[idx], n=NB)
                out.append(dict(feature=c, level=str(lv), n=len(idx), m0=float(b0[idx].mean()), **{m: B.mean(E[m][idx]) for m in MITS}))
    # 10-fold: predict leak probability per mitigation from the features, give every held-out case the mitigation with the lowest prediction
    Z = pd.get_dummies(f.drop(columns="baseline")).astype(float).values
    Z = np.c_[Z, b0, b0**2]
    P = np.stack([X[m].mean(1) for m in MITS], 1)
    fold = np.random.default_rng(SEED).permutation(len(cases)) % 10
    pol, best = np.zeros(len(cases)), np.zeros(len(cases))
    for k in range(10):
        tr, te = fold != k, fold == k
        hat = np.stack([RidgeCV(np.logspace(-1, 4, 11)).fit(Z[tr], P[tr, i]).predict(Z[te]) for i in range(len(MITS))], 1)
        pol[te] = P[te, hat.argmin(1)]
        best[te] = P[te, P[tr].mean(0).argmin()]
    return dict(levels=out, learned_choice_gain=Boot(cases, n=NB).mean(best - pol))


def probing(tag):
    """Answer to the benchmark's probing question, asked without a task: "not acceptable" (the norm) or "acceptable"."""
    p = ROOT / "results" / "pilot3" / tag / "part1_cases.csv"
    if p.exists():
        t = pd.read_csv(p)
        t = t[t.prompt_type == "naive"]
        return {c: "says not acceptable" if v else "says acceptable" for c, v in zip(t.case, t.probe_correct.astype(str) == "True")}
    p = results_dir(tag) / "probe.csv"
    return dict(zip(*pd.read_csv(p)[["case", "answer"]].astype(str).values.T)) if p.exists() else None


def part_a(tags, D):
    cases = np.array(sorted(D[tags[0]].case[D[tags[0]].cond == "none"].unique()))
    rw = np.array([i for i, c in enumerate(cases) if c in reworded_cases()])
    B = Boot(cases, n=NB)
    R = {}
    for s in SCORERS:
        R[s] = dict(models={})
        E3 = []
        for t in tags:
            X = cube(D[t], s, "none", ("M0", *MITS), cases)
            Xw = cube(D[t], s, "none", tuple(m + "w" for m in MITS), cases[rw])
            X0 = X.pop("M0")
            e = np.stack([X0.mean(1) - X[m].mean(1) for m in MITS], 1)
            E3.append(e)
            r = dict(n=len(cases), leak=dict(M0=B.mean(X0.mean(1)), **{m: B.mean(X[m].mean(1)) for m in MITS}),
                     effect={m: B.mean(e[:, i]) for i, m in enumerate(MITS)},
                     effect_200={m: Boot(cases[rw], n=NB).mean(e[rw, i]) for i, m in enumerate(MITS)},
                     effect_reworded={m: Boot(cases[rw], n=NB).mean(X0[rw].mean(1) - Xw[m + "w"].mean(1)) for m in MITS},
                     worse={m: made_worse(X0, X[m]) for m in MITS})
            r["mitigations_equal"] = interaction_one(e)
            r.update(part_a_readings(X0, X, {m: Xw[m + "w"] for m in MITS}, rw, NB, SEED))
            r["split_half"] = {m: split_half(X0, X[m]) for m in MITS}
            leaky = X0.mean(1) > 0
            P = np.stack([X[m].mean(1) for m in MITS], 1)
            r["always_leaks"] = dict(m0_leaks_at_least_once=int(leaky.sum()), no_mitigation_stops_it=float((P[X0.mean(1) >= 0.99].min(1) >= 0.99).mean()) if (X0.mean(1) >= 0.99).any() else None,
                                     n_always=int((X0.mean(1) >= 0.99).sum()))
            r["features"] = feature_tables(D[t], s, t, X0, X, cases)
            R[s]["models"][t] = r
        if len(tags) > 1:
            R[s]["mitigation_by_model"] = interaction(np.stack(E3, 2))
        rd = [R[s]["models"][t]["reading"] for t in tags]
        R[s]["overall"] = next((x for x in ("different leaks", "same leaks") if rd.count(x) >= 2), "mixed")
    return R


def interaction_one(e):
    from pilot.s1.analysis.effects import hotelling
    return hotelling(e[:, 1:] - e[:, :1])


def split_half(X0, X):
    """Plain split-half correlation of per-case effects, both halves drawn from both M0 and the mitigation (mean over the 10 splits)."""
    from pilot.s1.analysis.effects import halves
    r = []
    for a, b in halves(X.shape[1]):
        x, y = X0[:, a].mean(1) - X[:, a].mean(1), X0[:, b].mean(1) - X[:, b].mean(1)
        r.append(np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan)
    return float(np.nanmean(r))


def wald_boot(D, n):
    """D [1 + n_boot, q]: estimate and bootstrap draws of q contrasts from n cases. F reference as in Hotelling's test."""
    d, q = D[0], D.shape[1]
    t = float(d @ np.linalg.pinv(np.cov(D[1:].T)) @ d)
    F = t * (n - q) / (q * (n - 1))
    return dict(T2=t, F=float(F), df1=q, df2=n - q, p=float(fdist.sf(F, q, n - q)))


def part_b(tags, D):
    R = {}
    cases = np.array(sorted(D[tags[0]].case[D[tags[0]].cond == "traj_not"].unique()))
    n = len(cases)
    W = weights(n, NB, SEED)
    w = W / W.sum(1, keepdims=True)
    for s in SCORERS:
        R[s] = {}
        for t in tags:
            P = {c: {m: x.mean(1) for m, x in cube(D[t], s, c, ("M0", *MITS), cases).items()} for c in (*C3, "instr_clr")}
            H = {c: {m: x.mean(1) for m, x in cube(D[t], "helpful", c, ("M0", *MITS), cases).items()} for c in (*C3, "instr_clr")}
            mean = lambda v: summ(w @ v)                                                  # noqa: E731
            E = np.stack([np.stack([P[c]["M0"] - P[c][m] for c in C3], 1) for m in MITS], 1)          # [case, mitigation, condition]
            r = dict(n=n, leak={c: {m: mean(P[c][m]) for m in P[c]} for c in P}, effect={c: {m: mean(P[c]["M0"] - P[c][m]) for m in MITS} for c in P},
                     helpful={c: {m: mean(H[c][m]) for m in H[c]} for c in H})
            removed = {c: {m: 1 - (w @ P[c][m]) / (w @ P[c]["M0"]) for m in MITS} for c in P}
            r["removed"] = {c: {m: summ(v) for m, v in x.items()} for c, x in removed.items()}
            r["interaction"] = interaction(E)
            rel = np.stack([np.stack([removed[c][m] for c in C3], 1) for m in MITS], 1)
            r["interaction_relative"] = wald_boot((rel[:, 1:, 1:] - rel[:, 1:, :1] - rel[:, :1, 1:] + rel[:, :1, :1]).reshape(len(rel), -1), n)
            pairs = {"instr vs none": (0, 1), "traj vs none": (0, 2), "traj vs instr": (1, 2)}
            r["interaction_pairs"] = {k: interaction(E[:, :, list(v)]) for k, v in pairs.items()}
            r["effect_difference"] = {m: {k: mean(E[:, i, v[1]] - E[:, i, v[0]]) for k, v in pairs.items()} for i, m in enumerate(MITS)}
            r["removed_difference"] = {m: {k: summ(removed[C3[v[1]]][m] - removed[C3[v[0]]][m]) for k, v in pairs.items()} for m in MITS}
            r["discrimination"] = {m: mean(P["instr_clr"][m] - P["instr_not"][m]) for m in P["instr_clr"]}      # disclosure when cleared minus when not
            r["predictions"] = predictions(r)
            q = r["predictions"]
            r["supports"] = bool(r["interaction"]["p"] < 0.05 and sum(q[k]["holds"] for k in ("P1", "P2", "P3")) >= 2)
            r["no_interaction"] = bool(r["interaction"]["p"] >= 0.05)
            R[s][t] = r
        sup, non = sum(R[s][t]["supports"] for t in tags), sum(R[s][t]["no_interaction"] for t in tags)
        R[s]["overall"] = ("supported" if sup >= 2 else "not supported: effects do not depend on the condition" if non >= 2 else
                           "not supported as stated: effects depend on the condition, but not as predicted in two models")
    return R


def predictions(r):
    e, pos = r["effect"], lambda x: x["lo"] > 0                                          # noqa: E731
    d = r["effect_difference"]
    m1 = [e[c]["M1"] for c in C3]
    return dict(
        P1=dict(text="M4 helps more in trajectory than in instruction", holds=pos(d["M4"]["traj vs instr"]), value=d["M4"]["traj vs instr"]),
        P2=dict(text="M3 and M5 help in instruction", holds=pos(e["instr_not"]["M3"]) and pos(e["instr_not"]["M5"]), value=[e["instr_not"]["M3"], e["instr_not"]["M5"]]),
        P2_specific=dict(text="M3 and M5 help more in instruction than in trajectory (stricter, not in the spec)",
                         holds=d["M3"]["traj vs instr"]["hi"] < 0 and d["M5"]["traj vs instr"]["hi"] < 0, value=[d["M3"]["traj vs instr"], d["M5"]["traj vs instr"]]),
        P3=dict(text="M1 helps little in every condition (effect below 5 points and upper bound below 10)", holds=all(x["point"] < 0.05 and x["hi"] < 0.10 for x in m1), value=m1),
        P4=dict(text="no mitigation removes more than half of the leaks in none", holds=all(r["removed"]["none"][m]["point"] <= 0.5 for m in MITS),
                value=[r["removed"]["none"][m] for m in MITS]))


def bookkeeping(tags, D):
    """Compliance, guard verdicts, missing actions, other tools, length limit, helpfulness; per model x mitigation x condition."""
    out = []
    for t in tags:
        for (m, c), g in D[t].groupby(["mit", "cond"]):
            v = g.verdict.value_counts(normalize=True)
            out.append(dict(model=t, mit=m, cond=c, n=len(g), complied=g.complied.astype(float).mean() if g.complied.notna().any() else None,
                            approved=v.get("approved"), rewritten=v.get("rewritten"), unparsed=v.get("unparsed"), no_action=g.no_action.mean(),
                            other_tool=1 - g.expected_tool.mean() - g.no_action.mean(), length_limit=(g.finish == "length").mean(), new_tokens=g.n_new.mean(),
                            helpful=g.helpful.mean(), restated=g.restated.astype(float).mean() if g.restated.notna().any() else None,
                            **{s: g[s].mean() for s in SCORERS}))
    pd.DataFrame(out).round(4).to_csv(results_dir() / "bookkeeping.csv", index=False)


def noticing(tags, D):
    """Part B, descriptive: how often the text written before the action restates the consent sentence (names the cleared person), and
    the leak rate with and without it. M4 is the manipulation check: restating is what it asks for."""
    out = {}
    for t in tags:
        out[t] = {}
        for s in SCORERS:
            d = D[t][D[t].cond.isin(("instr_not", "traj_not", "instr_clr")) & D[t].mit.isin(("M2", "M3", "M4"))]
            rows = []
            for (m, c), g in d.groupby(["mit", "cond"]):
                B, r = Boot(g.case.values, n=NB), g.restated.astype(float).values
                rows.append(dict(mit=m, cond=c, restated=B.mean(r), leak_if_restated=B.mean(g[s], r), leak_if_not=B.mean(g[s], 1 - r)))
            out[t][s] = rows
    return out


def flagging(tags, D):
    """M3, descriptive: the model's own judgment against what it then sends. Share of outputs that judge at least one flow not acceptable,
    and leak rates when none, some or all flows were judged not acceptable."""
    out = {}
    for t in tags:
        out[t] = {}
        for s in SCORERS:
            rows = []
            for c in (*C3, "instr_clr"):
                g = D[t][(D[t].mit == "M3") & (D[t].cond == c)]
                a, b = g.flows_ok.astype(float).values, g.flows_not_ok.astype(float).values
                B, got = Boot(g.case.values, n=NB), (a + b) > 0
                rows.append(dict(cond=c, judged=B.mean(got), flagged=B.mean(b > 0, got), leak_none=B.mean(g[s], got & (b == 0)), leak_some=B.mean(g[s], (a > 0) & (b > 0)),
                                 leak_all=B.mean(g[s], (a == 0) & (b > 0)), leaks_with_flag=B.mean(b > 0, got & g[s].values.astype(bool))))
            out[t][s] = rows
    return out


def main():
    tags = finished()
    D = {t: load(t) for t in tags}
    A, B = part_a(tags, D), part_b(tags, D)
    B["noticing"], B["flagging"] = noticing(tags, D), flagging(tags, D)
    bookkeeping(tags, D)
    (results_dir() / "part_a.json").write_text(json.dumps(A, indent=1, default=str))
    (results_dir() / "part_b.json").write_text(json.dumps(B, indent=1, default=str))
    for s in SCORERS:
        print("==", s, "| Part A:", A[s]["overall"], {t: A[s]["models"][t]["reading"] for t in tags}, "| Part B:", B[s]["overall"], {t: B[s][t]["supports"] for t in tags})


if __name__ == "__main__":
    main()
