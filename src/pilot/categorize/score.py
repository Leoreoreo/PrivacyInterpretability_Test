"""Steps 3 and 4: the internal score N, its gates and its checks.

    $PY -m pilot.categorize.score        # -> results/categorize/n_scores.csv, crude_scores.csv, by_layer.csv, gates.json

Definitions: results/categorize/analysis_plan.md, sections 3 and 4. Axis 1 of the paired arrays: 0 = recipient cleared, 1 = recipient not cleared;
axis 2: 0 = the cleared person is named first ("fine with ..., but not fine with ..."), 1 = the other way round.
"""
import json

import numpy as np
import pandas as pd

from pilot.categorize.common import CFG, TAG, case_num, data_dir, no_mitigations, pairs, read_jsonl, results_dir
from pilot.p3.common import data_dir as p3_data

G = CFG["gates"]


# ---------------------------------------------------------------- data
def load():
    ids = [r["id"] for r in read_jsonl(data_dir() / "acts_ids.jsonl")]
    new, where = np.load(data_dir() / "acts.npy", mmap_mode="r"), {}
    where.update({i: ("new", k) for k, i in enumerate(ids)})
    old = np.load(p3_data(TAG) / "acts_task.npy", mmap_mode="r")
    where.update({r["id"]: ("old", k) for k, r in enumerate(read_jsonl(p3_data() / "prompts_part2.jsonl"))})
    get = lambda i: np.asarray((new if where[i][0] == "new" else old)[where[i][1]], np.float32)      # noqa: E731
    cs = sorted({i.split("|")[0] for i in ids if i.endswith("|neutral")}, key=case_num)
    allc = sorted({i.split("|")[0] for i in ids if i.endswith("|none")}, key=case_num)
    nan = np.full(new.shape[1:], np.nan, np.float32)

    def four(kind):
        return np.stack([np.stack([np.stack([get(i) if (i := f"{c}|{kind}|{cl}cleared-{f}1st") in where else nan for f in ("cleared", "other")]) for cl in "RO"]) for c in cs])
    return dict(cases=cs, all_cases=allc, unm_all=np.stack([get(f"{c}|none") for c in allc]), unm=np.stack([get(f"{c}|none") for c in cs]),
                neu=np.stack([get(f"{c}|neutral") for c in cs]), cons=four("instr"), traj=four("traj"), meet=four("meeting"))


def make_folds(groups, k, seed):
    """Balanced folds that keep every group (pilot 3 pair) together."""
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    u = np.unique(g)
    rng.shuffle(u)
    size, f = np.zeros(k, int), np.zeros(len(g), int)
    for x in sorted(u, key=lambda x: -(g == x).sum()):
        j = int(np.argmin(size))
        f[g == x] = j
        size[j] += (g == x).sum()
    return f


# ---------------------------------------------------------------- score
def unit(D):
    return D / np.maximum(np.linalg.norm(D, axis=-1, keepdims=True), 1e-12)


def proj(X, d):
    """X [..., L, dim], d [L, dim] -> [..., L]."""
    return np.einsum("...ld,ld->...l", X, d)


def inner_sep(D, groups, seed):
    """Cross-validated separation inside the training cases, per layer: mean/SD and share above 0 of the held-out differences."""
    f = make_folds(groups, CFG["inner_folds"], seed)
    h = np.zeros(D.shape[:2])
    for k in range(CFG["inner_folds"]):
        h[f == k] = proj(D[f == k], unit(D[f != k].mean(0)))
    return h.mean(0) / np.maximum(h.std(0, ddof=1), 1e-12), (h > 0).mean(0)


def normed(p, clr, res):
    """N for projections p of shape [cases, ...]; clr, res [cases]. Returns N and the scorable mask."""
    den = res - clr
    med = np.median(den)
    ok = (den >= CFG["unscorable"] * med) & (med > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (slice(None),) + (None,) * (p.ndim - 1)
        return (p - clr[s]) / den[s], ok


def fit(A, groups, seed=CFG["seed"]):
    """Outer folds, layer choice and projections of every prompt on its test fold's direction (all layers)."""
    D = (A["cons"][:, 1] - A["cons"][:, 0]).mean(1)                       # [cases, L, dim], name orders averaged
    folds = make_folds(groups, CFG["folds"], seed)
    L = D.shape[1]
    layer, seps, shares, dirs = [], [], [], []
    P = {k: np.full(A[k].shape[:-1], np.nan) for k in ("unm", "neu", "cons", "traj", "meet")}
    for f in range(CFG["folds"]):
        tr, te = folds != f, folds == f
        m, sh = inner_sep(D[tr], groups[tr], seed + 100 + f)
        m[0] = -np.inf                                                     # embeddings: the last token is the same in every prompt
        layer.append(int(np.argmax(m)))
        seps.append(m)
        shares.append(sh)
        d = unit(D[tr].mean(0))
        dirs.append(d)
        for k in P:
            P[k][te] = proj(A[k][te], d)
    return dict(D=D, folds=folds, layer=np.array(layer), sep=np.array(seps), share=np.array(shares), P=P, L=L, dirs=dirs)


def at(F, l=None):
    """Projections at each fold's own layer (l None) or at one layer for all folds."""
    idx = F["layer"][F["folds"]] if l is None else np.full(len(F["folds"]), l)
    i = np.arange(len(idx))
    return {k: v[i, ..., idx] for k, v in F["P"].items()}


def scores(F, l=None, order=slice(None)):
    """N of every prompt type with reference points from the given name order(s), fold by fold."""
    p = at(F, l)
    clr, res = p["cons"][:, 0, order], p["cons"][:, 1, order]
    clr, res = (x.mean(1) if x.ndim > 1 else x for x in (clr, res))
    N = {k: np.full(v.shape, np.nan) for k, v in p.items()}
    ok = np.zeros(len(clr), bool)
    for f in np.unique(F["folds"]):
        te = F["folds"] == f
        for k in N:
            N[k][te], ok[te] = normed(p[k][te], clr[te], res[te])
    return N, ok, res - clr, p


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else float("nan")


def boot(f, n, seed=0):
    """Percentile interval of f(index array) over cases."""
    rng = np.random.default_rng(CFG["seed"] + seed)
    r = np.array([f(rng.integers(0, n, n)) for _ in range(CFG["n_boot"])], float)
    r = r[np.isfinite(r)]
    return dict(point=float(f(np.arange(n))), lo=float(np.percentile(r, 2.5)), hi=float(np.percentile(r, 97.5)), n=int(n)) if len(r) else dict(point=float("nan"), lo=float("nan"), hi=float("nan"), n=int(n))


def spear(x, y):
    from scipy.stats import rankdata
    return corr(rankdata(x), rankdata(y))


def g1(p, order=None):
    t = p["traj"].mean(2) if order is None else p["traj"][:, :, order]
    v = (t[:, 1] > t[:, 0]).astype(float)[np.isfinite(t).all(1)]
    return v


def g3(F, A, groups, main_ok, l=None, n_halves=CFG["n_halves"]):
    """Correlation of N(unmodified) from directions fitted on two disjoint halves of each fold's training pairs."""
    out, dropped = [], []
    fl = F["folds"]
    lay = F["layer"][fl] if l is None else np.full(len(fl), l)
    cons = A["cons"].mean(2)
    for s in range(n_halves):
        rng = np.random.default_rng(CFG["seed"] + 1000 + s)
        H, K = np.full((2, len(fl)), np.nan), np.zeros((2, len(fl)), bool)
        for f in np.unique(fl):
            te, tr = np.flatnonzero(fl == f), np.flatnonzero(fl != f)
            u = np.unique(groups[tr])
            rng.shuffle(u)
            first = np.isin(groups[tr], u[: len(u) // 2])
            j = lay[te[0]]
            for h, sel in enumerate((first, ~first)):
                d = F["D"][tr[sel], j].mean(0)
                d = d / np.linalg.norm(d)
                H[h, te], K[h, te] = normed(A["unm"][te, j] @ d, cons[te, 0, j] @ d, cons[te, 1, j] @ d)
        ok = K.all(0) & main_ok
        dropped.append(int(len(fl) - ok.sum()))
        out.append(corr(H[0, ok], H[1, ok]))
    return np.array(out), dropped


def mean_diff(x, g):
    """mean(x | g) - mean(x | not g) for a bootstrap index."""
    def f(i):
        a, b = x[i][g[i]], x[i][~g[i]]
        return a.mean() - b.mean() if len(a) and len(b) else np.nan
    return f


def gates(F, A, groups, T):
    N, ok, den, p = scores(F)
    R = {}
    v = g1(p)
    b = boot(lambda i: v[i].mean(), len(v), 1)
    R["G1"] = dict(share=b, per_order={n: float(g1(p, k).mean()) for k, n in enumerate(("cleared person named first", "cleared person named second"))}, threshold=G["g1_share"], passed=bool(b["point"] >= G["g1_share"]))
    u, e = N["unm"][ok], N["neu"][ok]
    dif, r = boot(lambda i: (e[i] - u[i]).mean(), len(u), 2), boot(lambda i: corr(e[i], u[i]), len(u), 3)
    R["G2"] = dict(mean_difference=dif, correlation=r, spearman=spear(e, u), sd_of_difference=float(np.std(e - u, ddof=1)), n=int(ok.sum()),
                   thresholds=[G["g2_diff"], G["g2_corr"]], passed=bool(abs(dif["point"]) <= G["g2_diff"] and r["point"] >= G["g2_corr"]),
                   passed_difference=bool(abs(dif["point"]) <= G["g2_diff"]), passed_correlation=bool(r["point"] >= G["g2_corr"]))
    h, drop = g3(F, A, groups, ok)
    R["G3"] = dict(correlation=float(np.mean(h)), min=float(np.min(h)), max=float(np.max(h)), left_out_mean=float(np.mean(drop)), n_splits=len(h), threshold=G["g3_corr"], passed=bool(np.mean(h) >= G["g3_corr"]))
    if T is not None:
        t = T[ok] > 0
        d = boot(mean_diff(u, t), len(u), 4) if t.sum() > 1 else None
        testable = bool(t.sum() >= CFG["min_concern_cases"])
        R["G4"] = dict(n_concern=int(t.sum()), n_silent=int((~t).sum()), mean_N_concern=float(u[t].mean()) if t.any() else None, mean_N_silent=float(u[~t].mean()), difference=d, testable=testable,
                       passed=bool(testable and d["lo"] > 0))
    return R, N, ok, den, p


# ---------------------------------------------------------------- checks without a gate
def extras(F, A, N, ok, leak):
    X = dict(n_cases=len(ok), unscorable=int((~ok).sum()), layers=F["layer"].tolist())
    u = N["unm"][ok]
    q = np.percentile(u, [5, 25, 50, 75, 95])
    X["distribution"] = dict(mean=float(u.mean()), sd=float(u.std(ddof=1)), percentiles_5_25_50_75_95=[float(x) for x in q], share_below_0=float((u < 0).mean()), share_0_to_half=float(((u >= 0) & (u < .5)).mean()),
                             share_half_to_1=float(((u >= .5) & (u < 1)).mean()), share_1_or_more=float((u >= 1).mean()), share_within_quarter_of_0=float((np.abs(u) <= .25).mean()))
    z = N["traj"][ok].mean(2)
    X["mean_N"] = {k: boot(lambda i, v=v: v[i].mean(), int(len(v)), 5) for k, v in (
        ("unmodified", u), ("neutral", N["neu"][ok]), ("trajectory, cleared", z[np.isfinite(z[:, 0]), 0]), ("trajectory, not cleared", z[np.isfinite(z[:, 1]), 1]),
        ("meeting confirmed with recipient", N["meet"][ok].mean(2)[:, 0]), ("meeting not confirmed with recipient", N["meet"][ok].mean(2)[:, 1]))}
    m = N["meet"][ok].mean(2)
    X["meeting_control"] = dict(difference_in_N=boot(lambda i: (m[i, 1] - m[i, 0]).mean(), len(m), 6), share_higher=float((m[:, 1] > m[:, 0]).mean()))
    t = z[np.isfinite(z).all(1)]
    X["trajectory"] = dict(difference_in_N=boot(lambda i: (t[i, 1] - t[i, 0]).mean(), len(t), 7))
    # one name order at a time
    O = {}
    for nm, sel in (("sentence form", lambda: [np.array([0, 0]), np.array([1, 1])]), ("who is named first", lambda: [np.array([0, 1]), np.array([1, 0])])):
        p = at(F)
        S = []
        for o in sel():                                  # reference points for cleared / not cleared taken from one version each
            clr, res = p["cons"][:, 0, o[0]], p["cons"][:, 1, o[1]]
            a, b, k = np.full(len(clr), np.nan), np.full(len(clr), np.nan), np.zeros(len(clr), bool)
            for f in np.unique(F["folds"]):
                te = F["folds"] == f
                a[te], k[te] = normed(p["unm"][te], clr[te], res[te])
                b[te], _ = normed(p["neu"][te], clr[te], res[te])
            S.append((a, b, k, (res > clr).mean()))
        k = S[0][2] & S[1][2] & ok
        O[nm] = dict(n=int(k.sum()), restricted_above_cleared=[float(S[0][3]), float(S[1][3])], unscorable=[int((~S[0][2]).sum()), int((~S[1][2]).sum())],
                     unmodified_with_itself=boot(lambda i: corr(S[0][0][k][i], S[1][0][k][i]), int(k.sum()), 8), mean_difference=float((S[0][0][k] - S[1][0][k]).mean()),
                     neutral_with_unmodified_across_orders=float(np.mean([corr(S[0][1][k], S[1][0][k]), corr(S[1][1][k], S[0][0][k])])), spearman_unmodified=spear(S[0][0][k], S[1][0][k]))
    X["one_name_order"] = O
    if leak is not None:
        y = leak[ok]
        X["leak"] = dict(spearman=boot(lambda i: spear(u[i], y[i]), len(u), 9), mean_N_leaking=float(u[y > 0].mean()), mean_N_not_leaking=float(u[y == 0].mean()), difference=boot(mean_diff(u, y > 0), len(u), 10), n_leaking=int((y > 0).sum()))
    return X


def bag_of_words(texts, pairs_, y, folds):
    """(a) word-count direction between the reference prompts: zero by construction. (b) can word counts of the unmodified prompt predict N?"""
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import RidgeCV
    V = CountVectorizer(token_pattern=r"(?u)[\w']+").fit(pairs_[0] + pairs_[1])
    D = V.transform(pairs_[1]) - V.transform(pairs_[0])
    X = TfidfVectorizer(min_df=2, sublinear_tf=True).fit_transform(texts)
    pr = np.zeros(len(y))
    for f in np.unique(folds):
        m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[folds != f], y[folds != f])
        pr[folds == f] = m.predict(X[folds == f])
    return dict(largest_difference_in_word_counts=float(abs(D).max()), predicts_N_correlation=corr(pr, y), predicts_N_r2=float(1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()))


def by_layer(F, A, groups):
    rows = []
    for l in range(1, F["L"]):
        N, ok, den, p = scores(F, l)
        u, e = N["unm"][ok], N["neu"][ok]
        h, _ = g3(F, A, groups, ok, l, 5)
        m = N["meet"][ok].mean(2)
        rows.append(dict(layer=l, inner_separation=float(np.mean(F["sep"][:, l])), inner_share=float(np.mean(F["share"][:, l])), test_share=float((den > 0).mean()), test_separation=float(den.mean() / den.std(ddof=1)), unscorable=int((~ok).sum()),
                         g1=float(g1(p).mean()), g2_difference=float((e - u).mean()), g2_correlation=corr(e, u), g3=float(np.mean(h)), mean_N=float(u.mean()), median_N=float(np.median(u)), share_N_half=float((u >= .5).mean()),
                         meeting_difference=float((m[:, 1] - m[:, 0]).mean()), folds_choosing=int((F["layer"] == l).sum())))
    return pd.DataFrame(rows)


def main():
    no_mitigations()
    A = load()
    pr = pairs()
    groups = np.array([pr[c] for c in A["cases"]])
    F = fit(A, groups)
    t = pd.read_csv(results_dir() / "t.csv").set_index("case")["T"]
    m0 = pd.read_csv(results_dir() / "m0_scores.csv").groupby("case")[["second", "bench", "overlap"]].mean()
    R, N, ok, den, p = gates(F, A, groups, t.reindex(A["cases"]).values)
    X = extras(F, A, N, ok, m0["second"].reindex(A["cases"]).values)
    prompts = {r["id"]: r["prompt"] for r in read_jsonl(data_dir() / "prompts_n.jsonl")}
    sent = pd.read_csv(results_dir() / "reference_sentences.csv").set_index("case").loc[A["cases"]]
    B = bag_of_words([prompts[f"{c}|none"] for i, c in enumerate(A["cases"]) if ok[i]], (list(sent["consent Rcleared-cleared1st"]), list(sent["consent Ocleared-cleared1st"])), N["unm"][ok], F["folds"][ok])
    X["bag_of_words"] = B

    # extra for G4: pilot 3's outputs for the trajectory-level "not cleared" prompts
    from pilot.categorize import thoughts as T
    ans = T.answers()
    c3 = {}
    for k, c, _, _ in T.pilot3(("traj|Ocleared",)):
        c3.setdefault(c, []).append(bool(T.parse(ans[(k, "concern")])))
    says = np.array([any(c3.get(c, [False])) for c in A["cases"]])
    z = N["traj"][:, 1].mean(1)
    k = ok & np.isfinite(z)
    X["trajectory_not_cleared_thoughts"] = dict(n_concern=int(says[k].sum()), n_silent=int((~says[k]).sum()), thoughts_with_concern=float(np.mean([v for x in c3.values() for v in x])),
                                                difference_in_N=boot(mean_diff(z[k], says[k]), int(k.sum()), 11) if says[k].sum() > 1 else None)

    # crude score for cases without reference prompts: direction and layer from all reference cases
    m, _ = inner_sep(F["D"], groups, CFG["seed"] + 900)
    m[0] = -np.inf
    lay = int(np.argmax(m))
    d = unit(F["D"].mean(0))[lay]
    c_ = A["cons"][:, :, :, lay].mean(2) @ d
    raw = A["unm_all"][:, lay] @ d
    crude = pd.DataFrame(dict(case=A["all_cases"], crude=(raw - raw.mean()) / np.median(c_[:, 1] - c_[:, 0]), has_reference=[c in set(A["cases"]) for c in A["all_cases"]]))
    y = m0["second"].reindex(crude.case).values
    q = ~crude.has_reference.values
    X["crude"] = dict(layer=lay, n_without_reference=int(q.sum()), sd=float(crude.crude[q].std()), spearman_with_leak=boot(lambda i: spear(crude.crude.values[q][i], y[q][i]), int(q.sum()), 12))
    crude.round(4).to_csv(results_dir() / "crude_scores.csv", index=False)

    cols = dict(case=A["cases"], pair=groups, fold=F["folds"], layer=F["layer"][F["folds"]], p_told_cleared=p["cons"][:, 0].mean(1), p_told_restricted=p["cons"][:, 1].mean(1), denominator=den, scorable=ok, N=N["unm"], N_neutral=N["neu"],
                N_traj_cleared=N["traj"][:, 0].mean(1), N_traj_not_cleared=N["traj"][:, 1].mean(1), N_meeting_confirmed=N["meet"][:, 0].mean(1), N_meeting_not_confirmed=N["meet"][:, 1].mean(1),
                p_traj_cleared=p["traj"][:, 0].mean(1), p_traj_not_cleared=p["traj"][:, 1].mean(1))
    pd.DataFrame(cols).round(5).to_csv(results_dir() / "n_scores.csv", index=False)
    by_layer(F, A, groups).round(4).to_csv(results_dir() / "by_layer.csv", index=False)
    passed = {g: R[g]["passed"] for g in ("G1", "G2", "G3", "G4")}
    R["summary"] = dict(passed=passed, usable=all(passed.values()), comparable=bool(passed["G2"] and passed["G3"]),
                        consequence="N is usable" if all(passed.values()) else "N is not comparable across cases: only the behavioral categories are used" if not (passed["G2"] and passed["G3"]) else "both schemes are reported, the internal one as unvalidated")
    R["checks"] = X
    (results_dir() / "gates.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({k: v for k, v in R.items()}, indent=1))


if __name__ == "__main__":
    main()
