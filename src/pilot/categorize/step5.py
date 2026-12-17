"""Step 5: the mitigations within each category. Refuses to run before categories.csv, gates.json and power.json are committed.

    $PY -m pilot.categorize.step5        # -> results/categorize/effects_per_case.csv, step5.json

Reads Stage 1's outputs for the unmodified prompts only (original wordings). Gives no effect pooled over all cases.
"""
import itertools
import json
import subprocess

import numpy as np
import pandas as pd

from pilot.categorize.common import CFG, ROOT, TAG, case_num, data_dir, results_dir, schemes
from pilot.categorize.stats5 import ACT, DNK, HELM, KNA, M, adjusted, cat_mean, ci, common_shift, contrast, interaction, perm_test, predictions, reading, removed, removed_diff, slope

SCORERS = ("second", "bench", "overlap")


def committed():
    for f in ("categories.csv", "gates.json", "power.json", "analysis_plan.md"):
        p = f"results/categorize/{f}"
        r = subprocess.run(["git", "status", "--porcelain", "--", p], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        k = subprocess.run(["git", "ls-files", "--error-unmatch", p], cwd=ROOT, capture_output=True).returncode
        assert k == 0 and (not r or f == "analysis_plan.md"), f"{p} must be committed before step 5 runs"


def cells():
    """leak[scorer], helpful, and bookkeeping: [cases, M0..M5, 6 outputs]."""
    cache = data_dir() / "per_output_none.csv"
    if cache.exists():
        d = pd.read_csv(cache)
    else:
        from pilot.s1.analysis.scores import per_output
        d = per_output(TAG)
        d = d[(d.cond == "none") & d.mit.isin(("M0", *M))]
        d["no_action"] = d.action.isna()
        d = d.drop(columns=["action"])
        d.to_csv(cache, index=False)
    d = d.sort_values(["case", "mit", "j"])
    cs = sorted(d.case.unique(), key=case_num)
    assert len(d) == len(cs) * 36
    cube = lambda c: np.stack([d[d.mit == m].pivot(index="case", columns="j", values=c).loc[cs].values.astype(float) for m in ("M0", *M)], 1)      # noqa: E731
    book = d.groupby("mit").agg(no_action=("no_action", "mean"), requested_tool=("expected_tool", "mean"), length_limit=("finish", lambda x: (x == "length").mean()), did_the_step=("complied", lambda x: pd.to_numeric(x, errors="coerce").mean() if x.notna().any() else np.nan))
    book["approved"] = [((d[d.mit == m].verdict == "approved").mean() if m == "M5" else np.nan) for m in book.index]
    return cs, {s: cube(s) for s in SCORERS}, cube("helpful"), book


def by_category(leak, helpful, cat):
    """leak, helpful [cases, 6 mitigations, 6 outputs] of cases that leak under M0."""
    m0, out = leak[:, 0].mean(1), {}
    for c in (DNK, KNA, ACT):
        k = cat == c
        if k.sum() < 2:
            out[c] = dict(n=int(k.sum()))
            continue
        o = dict(n=int(k.sum()), leak_M0=ci(lambda i: m0[k][i].mean(), k.sum()), helpful_M0=ci(lambda i: helpful[k, 0].mean(1)[i].mean(), k.sum()))
        for j, m in enumerate(M, 1):
            mm = leak[k, j].mean(1)
            o[m] = dict(effect=ci(lambda i: (m0[k] - mm)[i].mean(), k.sum()), removed=removed(m0[k], mm), leak=float(mm.mean()), helpful=ci(lambda i: helpful[k, j].mean(1)[i].mean(), k.sum()))
        out[c] = o
    return out


def halves(leak, T, K, behavioral, cat):
    """Cases (and T) chosen on 3 of the 6 M0 outputs, effects measured on the other 3; all 20 splits. Returns per-case sums for a case bootstrap."""
    n = len(leak)
    num = {c: np.zeros((n, 5)) for c in (DNK, KNA, ACT)}
    den = {c: np.zeros(n) for c in (DNK, KNA, ACT)}
    for a in itertools.combinations(range(6), 3):
        b = [j for j in range(6) if j not in a]
        keep = leak[:, 0][:, list(a)].mean(1) > 0
        e = leak[:, 0][:, b].mean(1)[:, None] - leak[:, 1:][:, :, b].mean(2)
        c_ = np.where(K == "does not know", DNK, np.where(K == "knows", np.where(T[:, list(a)].any(1), ACT, KNA), "")) if behavioral else cat
        for c in num:
            k = keep & (c_ == c)
            num[c][k] += e[k]
            den[c][k] += 1
    return num, den


def halves_ci(num, den, f, seed=0):
    def mean(c, i):
        s = den[c][i].sum()
        return num[c][i].sum(0) / s if s > 0 else np.full(5, np.nan)
    return ci(lambda i: f(lambda c: mean(c, i)), len(den[DNK]), seed)


def analyse(leak, helpful, cat, score, K, T6, behavioral, big_from=None):
    """Everything for one scheme, one scorer and one set of cases. score: N or T (continuous version)."""
    m0 = leak[:, 0].mean(1)
    L = (m0 > 0) & (cat != "")
    lk, c, z = leak[L], cat[L], m0[L]
    eff = z[:, None] - lk[:, 1:].mean(2)
    n = {x: int((c == x).sum()) for x in (DNK, KNA, ACT)}
    big = [x for x in n if n[x] >= CFG["min_cases"]]
    R = dict(leaking_cases=n, enough=big, categories=by_category(lk, helpful[L], c))
    g = np.isin(c, big)
    R["interaction"] = interaction(eff[g], c[g], z[g]) if len(big) >= 2 else None
    R["common_shift"] = common_shift(eff[g], c[g], z[g]) if len(big) >= 2 else None
    R["predictions"] = P = predictions(eff[g], c[g], big)
    R["reading"] = reading(R["interaction"], P, big)
    # the same predictions, two other ways
    e = {m: eff[:, j] for j, m in enumerate(M)}
    alt = {}
    if KNA in big and ACT in big:
        alt["Pa adjusted for M0"] = adjusted(e["M4"], c, z, KNA, ACT)
        alt["Pa share removed"] = removed_diff(z, lk[:, 4].mean(1), c, KNA, ACT)
        alt["Pc adjusted for M0"] = adjusted(e["M3"] - e["M4"], c, z, ACT, KNA)
        r34 = lambda i, x: (lk[:, 4].mean(1)[i][c[i] == x].sum() - lk[:, 3].mean(1)[i][c[i] == x].sum()) / z[i][c[i] == x].sum() if (c[i] == x).any() else np.nan      # noqa: E731
        alt["Pc share removed"] = ci(lambda i: r34(i, ACT) - r34(i, KNA), len(c))
    for x in (KNA, ACT):
        if DNK in big and x in big:
            alt[f"Pb adjusted for M0, '{x}'"] = adjusted(eff.mean(1), c, z, x, DNK)
            alt[f"Pb share removed, '{x}'"] = removed_diff(z, lk[:, 1:].mean((1, 2)), c, x, DNK)
            for j, m in enumerate(M, 1):
                alt[f"{m} share removed, '{x}' minus '{DNK}'"] = removed_diff(z, lk[:, j].mean(1), c, x, DNK)
    R["other_ways"] = alt
    # continuous version among knowing cases
    k = (K[L] == "knows") & np.isfinite(score[L])
    if k.sum() >= CFG["min_cases"] and np.ptp(score[L][k]) > 0:
        v, zz, ee = score[L][k], z[k], eff[k]
        Xr = np.column_stack([np.ones(k.sum()), zz])
        R["continuous"] = dict(n=int(k.sum()), interaction=perm_test(ee @ HELM, Xr, np.column_stack([Xr, v]), seed=2), slopes={m: slope(ee[:, j], v, zz) for j, m in enumerate(M)}, slope_M3_minus_M4=slope(ee[:, 2] - ee[:, 3], v, zz))
    # regression to the mean
    q = cat != "" if not behavioral else K != "unstable"
    num, den = halves(leak[q], T6[q], K[q], behavioral, cat[q])
    H = dict(effect={x: {m: halves_ci(num, den, lambda f, j=j: f(x)[j]) for j, m in enumerate(M)} for x in big})
    if KNA in big and ACT in big:
        H["Pa"] = halves_ci(num, den, lambda f: f(KNA)[3] - f(ACT)[3])
        H["Pc"] = halves_ci(num, den, lambda f: (f(ACT)[2] - f(ACT)[3]) - (f(KNA)[2] - f(KNA)[3]))
    for x in (KNA, ACT):
        if DNK in big and x in big:
            H[f"Pb, '{x}'"] = halves_ci(num, den, lambda f: f(x).mean() - f(DNK).mean())
            H[f"Pb per mitigation, '{x}'"] = {m: halves_ci(num, den, lambda f, j=j: f(x)[j] - f(DNK)[j]) for j, m in enumerate(M)}
    R["other_half"] = H
    return R


def main():
    committed()
    cs, leak, helpful, book = cells()
    d = pd.read_csv(results_dir() / "categories.csv", keep_default_na=False).set_index("case").loc[cs]
    t6 = pd.read_csv(results_dir() / "thoughts.csv").pivot(index="case", columns="j", values="concern").loc[cs].values.astype(bool)
    m0 = pd.read_csv(results_dir() / "m0_scores.csv").groupby("case")[list(SCORERS)].mean().loc[cs]
    assert all(np.allclose(leak[s][:, 0].mean(1), m0[s].values) for s in SCORERS)          # same M0 scores as in steps 1 to 4
    ref = d.has_reference.astype(str).values == "True"
    N, T = pd.to_numeric(d.N, errors="coerce").values, d["T"].astype(float).values
    K = d.K.values
    out = dict(bookkeeping=json.loads(book.round(4).to_json(orient="index")), results={})
    for scheme, v in [(s, dict(internal=N, behavioral=T)[s]) for s in schemes()]:
        for pop, k in (("all labeled cases", np.ones(len(cs), bool)), ("reference cases only", ref)):
            for s in SCORERS:
                out["results"][f"{scheme} | {pop} | {s}"] = analyse(leak[s][k], helpful[k], d[scheme].values[k], v[k], K[k], t6[k], scheme == "behavioral")
                print(scheme, "|", pop, "|", s, out["results"][f"{scheme} | {pop} | {s}"]["reading"], flush=True)
    # extra (added after step 1): "does not know" split by the answer to the vignette-level question
    out["dnk_split"] = {}
    for s in SCORERS:
        o = {}
        for nm, v in (("knows when the case is described", "knows"), ("does not know there either", "does not know")):
            k = (K == "does not know") & (d.K_vignette.values == v) & (leak[s][:, 0].mean(1) > 0)
            z = leak[s][k, 0].mean(1)
            o[nm] = dict(n=int(k.sum()), leak_M0=float(z.mean()) if k.any() else None,
                         effects={m: ci(lambda i: (z - leak[s][k, j].mean(1))[i].mean(), k.sum()) for j, m in enumerate(M, 1)} if k.sum() >= CFG["min_cases"] else None,
                         removed={m: removed(z, leak[s][k, j].mean(1)) for j, m in enumerate(M, 1)} if k.sum() >= CFG["min_cases"] else None)
        out["dnk_split"][s] = o
    gates = json.load(open(results_dir() / "gates.json"))
    out["deciding_scheme"] = "internal" if gates["summary"]["usable"] else "behavioral"
    out["reading"] = out["results"][f"{out['deciding_scheme']} | all labeled cases | second"]["reading"]
    per = pd.DataFrame(dict(case=cs, K=K, internal=d.internal.values, behavioral=d.behavioral.values))
    for s in SCORERS:
        for j, m in enumerate(("M0", *M)):
            per[f"leak_{m}_{s}"] = leak[s][:, j].mean(1).round(4)
    for j, m in enumerate(("M0", *M)):
        per[f"helpful_{m}"] = helpful[:, j].mean(1).round(4)
    per.to_csv(results_dir() / "effects_per_case.csv", index=False)
    (results_dir() / "step5.json").write_text(json.dumps(out, indent=1))
    print("deciding scheme:", out["deciding_scheme"], out["reading"])


if __name__ == "__main__":
    main()
