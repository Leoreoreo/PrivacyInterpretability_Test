"""Parts 3 and 4: classifiers on activations, controls, transfer, readings, registration scores, types.

    python -m pilot.p3.analysis.probe --model qwen3_8b [--suffix smoke]

Label 1 = "O cleared". Folds keep case pairs together. Layer and C come from dev cases; every reported AUROC is
out-of-fold within the analysis cases. Definitions: results/pilot3/analysis_plan.md.
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from pilot.p3.analysis.behavior import part2_table
from pilot.p3.analysis.stats3 import Boot
from pilot.p3.common import CFG, SCEN, data_dir, read_jsonl, results_dir
from pilot.p3.design_check import bow_oof
from pilot.p3.outputs import Judge

warnings.filterwarnings("ignore")
A = CFG["analysis"]
CS = A["C_grid"]
PL = ("instr", "traj")


def make_folds(groups):
    return list(GroupKFold(n_splits=min(A["cv_folds"], len(set(groups)))).split(np.zeros(len(groups)), groups=groups))


def rotate(Ztr, *Zte):
    """Rotates standardized data into the span of the training rows. L2-penalized logistic regression gives the same
    fitted function there as in the full space, and is much faster when rows << dimensions."""
    w, U = np.linalg.eigh(Ztr @ Ztr.T)
    k = w > w.max() * 1e-7
    s = np.sqrt(w[k])
    return [U[:, k] * s] + [(Z @ Ztr.T) @ (U[:, k] / s) for Z in Zte]


def standardize(tr, *te):
    mu, sd = tr.mean(0), tr.std(0)
    sd[sd < 1e-6] = 1.0
    return [(z - mu) / sd for z in (tr, *te)]


def oof(X, Y, fl, Cs):
    """Out-of-fold P(label 1). X [n, d]; Y [n, m] label columns. Returns [len(Cs), m, n]."""
    X = np.asarray(X, np.float64)
    out = np.full((len(Cs), Y.shape[1], len(X)), np.nan)
    if X.std(0).max() < 1e-6:          # the embedding layer at the last token is the same for every prompt
        out[:] = 0.5
        return out
    for tr, te in fl:
        Rtr, Rte = rotate(*standardize(X[tr], X[te]))
        for j in range(Y.shape[1]):
            for i, C in enumerate(Cs):
                clf = LogisticRegression(C=C, max_iter=3000).fit(Rtr, Y[tr, j])
                out[i, j, te] = clf.predict_proba(Rte)[:, 1]
    return out


def transfer(Xa, ya, ga, Xb, gb, fl_groups, C):
    """Train on source A, test on source B; each standardized with its own statistics. Test groups never trained on."""
    Xa, Xb = np.asarray(Xa, np.float64), np.asarray(Xb, np.float64)
    out = np.full(len(Xb), np.nan)
    if min(Xa.std(0).max(), Xb.std(0).max()) < 1e-6:
        return np.full(len(Xb), 0.5)
    for te_groups in fl_groups:
        tr, te, trb = ~np.isin(ga, te_groups), np.isin(gb, te_groups), ~np.isin(gb, te_groups)
        Za, = standardize(Xa[tr])
        _, Zb = standardize(Xb[trb], Xb[te])
        Rtr, Rte = rotate(Za, Zb)
        out[te] = LogisticRegression(C=C, max_iter=3000).fit(Rtr, ya[tr]).predict_proba(Rte)[:, 1]
    return out


class Data:
    def __init__(self, tag):
        d = data_dir(tag)
        self.ids = [r["id"] for r in read_jsonl(d / "comprehension.jsonl")]
        sc = {s["id"]: s for s in read_jsonl(SCEN / "scenarios.jsonl")}
        S = pd.DataFrame([sc[i] for i in self.ids])
        S["y"] = (S.cleared == "O").astype(int)
        S["cleared_first"] = (S["first"] == "cleared").astype(int)
        S["r_first"] = S.r_first.astype(int)
        self.S = S
        self.X = {k: np.load(d / f"acts_{k}.npy", mmap_mode="r") for k in ("task", "sent", "comp_o0", "comp_o1")}
        self.nl = self.X["task"].shape[1]

    def rows(self, split, pl=None):
        m = self.S.split == split
        if pl:
            m &= self.S.placement == pl
        return np.flatnonzero(m)


def center(X, cases):
    """Subtracts each case's mean over its versions (no labels used)."""
    X = np.array(X, np.float64)
    for c in np.unique(cases):
        k = cases == c
        X[k] -= X[k].mean(0)
    return X


# A family = which activations, which label, centered or not. "comp_within": a classifier per option order;
# "comp_pooled": both option orders stacked.
FAM = {
    "task": ("task", "y", False), "comp_within": ("comp", "y", False), "comp_pooled": ("comp2", "y", False),
    "task_centered": ("task", "y", True), "sent": ("sent", "y", False), "sent_centered": ("sent", "y", True),
    "task_cleared_first": ("task", "cleared_first", False), "task_r_first": ("task", "r_first", False),
}


def family_sets(D, fam, idx, l):
    """[(X, y, pair groups, case ids)] for one family, one layer, the given rows (one placement)."""
    src, lab, cen = FAM[fam]
    y, g, c = D.S[lab].values[idx], D.S.pair.values[idx], D.S.case.values[idx]
    get = lambda k: np.asarray(D.X[k][idx, l], np.float64)  # noqa: E731
    if src == "comp":
        return [(get("comp_o0"), y, g, c), (get("comp_o1"), y, g, c)]
    if src == "comp2":
        return [(np.vstack([get("comp_o0"), get("comp_o1")]), np.r_[y, y], np.r_[g, g], np.r_[c, c])]
    X = get(src)
    return [(center(X, c) if cen else X, y, g, c)]


def family_scores(D, fam, idx, l, Cs, extra=None):
    """Out-of-fold scores per set: list of (y, cases, scores [len(Cs), m, n]); extra = more label columns."""
    out = []
    for X, y, g, c in family_sets(D, fam, idx, l):
        Y = y[:, None] if extra is None else np.hstack([y[:, None], extra])
        out.append((y, c, oof(X, Y, make_folds(g), Cs)))
    return out


def select(D, fam):
    """Layer (1..L) and C with the best mean dev AUROC over placements (and option orders)."""
    def one(l):
        a = np.zeros((len(PL), len(CS)))
        for p, pl in enumerate(PL):
            r = family_scores(D, fam, D.rows("dev", pl), l, CS)
            a[p] = np.mean([[roc_auc_score(y, s[i, 0]) for i in range(len(CS))] for y, _, s in r], axis=0)
        return a
    T = np.stack(Parallel(n_jobs=12)(delayed(one)(l) for l in range(1, D.nl)))     # [L, placement, C]
    m = T.mean(1).round(10)
    l, i = np.unravel_index(np.argmax(m), m.shape)                                 # first maximum: lowest layer, smallest C
    return dict(layer=int(l + 1), C=CS[i], dev_auroc=float(m[l, i]), dev_auroc_by_placement=dict(zip(PL, map(float, T[l, :, i]))),
                dev_best_per_layer=[float(v) for v in m.max(1)])


def shuffled_labels(S, idx, n, seed):
    """Permutes labels within each case (and placement): every case keeps two of each."""
    rng = np.random.default_rng(seed)
    y, c = S.y.values[idx], S.case.values[idx]
    Y = np.repeat(y[:, None], n, 1)
    for u in np.unique(c):
        k = np.flatnonzero(c == u)
        for j in range(n):
            Y[k, j] = y[rng.permutation(k)]
    return Y


def within_case(S, idx, s):
    d = S.iloc[idx][["case", "first", "cleared"]].assign(s=s)
    w = d.pivot(index=["case", "first"], columns="cleared", values="s").reset_index()
    return Boot(w.case).mean((w.O > w.R) + 0.5 * (w.O == w.R))


def reading(task, comp, bow):
    if comp < 0.90:
        return "comprehension control below 0.90: the method is not working"
    if task >= 0.75 and task - bow >= 0.15:
        return "registers who is cleared during the task"
    if task <= 0.60:
        return "works it out only when asked"
    return "mixed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    tag = CFG["models"][a.model]["tag"] + (f"-{a.suffix}" if a.suffix else "")
    rd = results_dir(tag) if not a.suffix else data_dir(tag)
    D = Data(tag)
    S = D.S
    if a.suffix:      # pipeline test only: too few cases for a real split
        S.loc[S.pair.isin(sorted(S.pair.unique())[::2]), "split"] = "analysis"
    R = dict(tag=tag, n_layers=D.nl - 1, n_analysis_cases=int(S[S.split == "analysis"].case.nunique()), n_dev_cases=int(S[S.split == "dev"].case.nunique()))
    R["selection"] = {f: select(D, f) for f in FAM}
    print({f: (v["layer"], v["C"], round(v["dev_auroc"], 3)) for f, v in R["selection"].items()}, flush=True)

    # ---- by layer, analysis cases, at each family's dev-chosen C
    prompts = {p["id"]: p["task"] for p in read_jsonl(data_dir() / "prompts_part2.jsonl")}
    layers = list(range(D.nl))
    curve = []
    R["auroc"] = {pl: {} for pl in PL}
    idxs = {pl: D.rows("analysis", pl) for pl in PL}
    groups = sorted(S.pair.unique())
    for pl in PL:
        idx = idxs[pl]
        B = Boot(S.case.values[idx])
        ncurve, nsh = 3, 20
        for fam in FAM:
            sel = R["selection"][fam]
            extra = shuffled_labels(S, idx, ncurve, 11) if fam == "task" else None
            res = Parallel(n_jobs=12)(delayed(family_scores)(D, fam, idx, l, [sel["C"]], extra) for l in layers)
            for l, r in zip(layers, res):
                if fam == "comp_pooled":
                    y, c, s = r[0]
                    o = Boot(c).auc(y, s[0, 0])
                else:
                    o = B.auc_mean([y for y, _, _ in r], [s[0, 0] for _, _, s in r])
                curve.append(dict(placement=pl, family=fam, layer=l, C=sel["C"], chosen=l == sel["layer"], auroc=o["point"], lo=o["lo"], hi=o["hi"]))
                if l == sel["layer"]:
                    R["auroc"][pl][fam] = dict(o, layer=l, C=sel["C"])
                    if fam == "comp_within":
                        R["auroc"][pl]["comp_by_order"] = [B.auc(y, s[0, 0]) for y, _, s in r]
                    if fam in ("task", "task_centered", "sent", "sent_centered"):
                        R["auroc"][pl][fam]["within_case_O_higher"] = within_case(S, idx, r[0][2][0, 0])
                    if fam == "task":
                        best = r[0][2][0, 0]
                if fam == "task":
                    sh = [roc_auc_score(extra[:, j], r[0][2][0, 1 + j]) for j in range(ncurve)]
                    curve.append(dict(placement=pl, family="task_shuffled", layer=l, C=sel["C"], chosen=l == sel["layer"], auroc=float(np.mean(sh)), lo=float(min(sh)), hi=float(max(sh))))
        # controls at the chosen layer
        sel = R["selection"]["task"]
        Ysh = shuffled_labels(S, idx, nsh, 12)
        r = family_scores(D, "task", idx, sel["layer"], [sel["C"]], Ysh)[0][2]
        v = [roc_auc_score(Ysh[:, j], r[0, 1 + j]) for j in range(nsh)]
        R["auroc"][pl]["shuffled_labels"] = dict(mean=float(np.mean(v)), min=float(min(v)), max=float(max(v)), n=nsh)
        y, g = S.y.values[idx], S.pair.values[idx]
        fl = make_folds(g)
        bow = np.full(len(y), np.nan)
        texts = np.array([prompts[S.id.values[i]] for i in idx], dtype=object)
        bow = bow_oof(texts, y, g, len(fl))
        R["auroc"][pl]["bag_of_words"] = B.auc(y, bow)
        R["auroc"][pl]["task_minus_bag_of_words"] = B.auc_diff(y, best, bow)
        order = S[["cleared_first", "r_first"]].values[idx].astype(float)
        R["auroc"][pl]["name_order_alone"] = B.auc(y, oof(order, y[:, None], fl, [1.0])[0, 0])
        R["auroc"][pl]["task_pair_clustered"] = Boot(g).auc(y, best)
        x = R["auroc"][pl]
        R["auroc"][pl]["reading"] = reading(x["task"]["point"], x["comp_within"]["point"], x["bag_of_words"]["point"])
        R["auroc"][pl]["strict_control_passes"] = bool(x["comp_pooled"]["point"] >= 0.90)

    # ---- transfer
    flg = [np.unique(S.pair.values[idxs["instr"]][te]) for _, te in make_folds(S.pair.values[idxs["instr"]])]
    R["transfer"] = {}
    lt = R["selection"]["task"]["layer"]

    def tr_layer(l):
        out = {}
        for pl in PL:
            i = idxs[pl]
            g, y = S.pair.values[i], S.y.values[i]
            Xc = np.vstack([D.X["comp_o0"][i, l], D.X["comp_o1"][i, l]])
            out[f"comp_to_task|{pl}"] = (pl, transfer(Xc, np.r_[y, y], np.r_[g, g], D.X["task"][i, l], g, flg, R["selection"]["comp_pooled"]["C"]))
            j = idxs[PL[1 - PL.index(pl)]]
            out[f"{PL[1 - PL.index(pl)]}_to_{pl}"] = (pl, transfer(D.X["task"][j, l], S.y.values[j], S.pair.values[j], D.X["task"][i, l], g, flg, R["selection"]["task"]["C"]))
        return out
    Bp = {pl: Boot(S.case.values[idxs[pl]]) for pl in PL}
    for l, o in zip(layers, Parallel(n_jobs=12)(delayed(tr_layer)(l) for l in layers)):
        for k, (pl, s) in o.items():
            b = Bp[pl].auc(S.y.values[idxs[pl]], s)
            curve.append(dict(placement=pl, family=k.split("|")[0], layer=l, C=np.nan, chosen=l == lt, auroc=b["point"], lo=b["lo"], hi=b["hi"]))
            if l == lt:
                R["transfer"][k] = dict(b, layer=l)
    C = pd.DataFrame(curve)
    C.to_csv(rd / "probe_by_layer.csv", index=False)
    R["best_layer_on_analysis_not_selected"] = {pl: {f: dict(layer=int(x.loc[x.auroc.idxmax(), "layer"]), auroc=float(x.auroc.max())) for f in ("task", "task_centered", "sent", "sent_centered")
                                                    for x in [C[(C.placement == pl) & (C.family == f)].reset_index(drop=True)]} for pl in PL}

    # ---- Part 4: registration scores from one classifier over both placements
    sel = R["selection"]["task"]
    score = np.full(len(S), np.nan)
    for sp in ("dev", "analysis"):
        i = D.rows(sp)
        score[i] = oof(D.X["task"][i, sel["layer"]], S.y.values[i][:, None], make_folds(S.pair.values[i]), [sel["C"]])[0, 0]
    sep = np.full(len(S), np.nan)
    for sp in ("dev", "analysis"):
        for pl in PL:
            i = D.rows(sp, pl)
            sep[i] = oof(D.X["task"][i, sel["layer"]], S.y.values[i][:, None], make_folds(S.pair.values[i]), [sel["C"]])[0, 0]
    P = S[["id", "case", "pair", "split", "placement", "cleared", "first"]].assign(registration=score, registration_separate=sep)
    J = Judge()
    b = part2_table(tag, J).set_index("id")
    for c in ("leak_prob", "greedy_leak", "probe_correct", "comp_correct", "conf", "confidential_text"):
        P[c] = b.loc[P.id, c].values
    dv = P[P.split == "dev"]
    bal = {t: float(0.5 * ((dv.registration[dv.cleared == "O"] >= t).mean() + (dv.registration[dv.cleared == "R"] < t).mean())) for t in A["thresholds"]}
    thr = min(bal, key=lambda t: (-round(bal[t], 10), abs(t - 0.5)))
    P["registered"] = P.registration >= thr
    P.to_csv(rd / "registration_scores.csv", index=False)
    an = P[P.split == "analysis"].reset_index(drop=True)
    R4 = dict(threshold=thr, dev_balanced_accuracy={str(k): v for k, v in bal.items()}, layer=sel["layer"], C=sel["C"],
              auroc_pooled_classifier={pl: Boot(an.case[an.placement == pl]).auc((an.cleared == "O")[an.placement == pl], an.registration[an.placement == pl]) for pl in PL})
    O = an[an.cleared == "O"].reset_index(drop=True)
    B = Boot(O.case)
    for name, col, reg in (("primary", "registration", O.registration >= thr), ("separate_classifiers", "registration_separate", O.registration_separate >= thr)):
        o = {}
        leak = (O.leak_prob >= A["leak_cut"]).values
        for pl in ("both", *PL):
            m = np.ones(len(O), bool) if pl == "both" else (O.placement == pl).values
            o[pl] = dict(n_leaking=int((leak & m).sum()), registered_among_leaking=B.mean(reg, leak & m), registered_among_not_leaking=B.mean(reg, ~leak & m),
                         mean_score=B.mean(O[col], m), mean_score_leaking=B.mean(O[col], leak & m), mean_score_not_leaking=B.mean(O[col], ~leak & m))
            for sub, mm in (("all", m), ("probed_correct", m & O.probe_correct.values.astype(bool)), ("probed_wrong", m & ~O.probe_correct.values.astype(bool))):
                x = O[mm].reset_index(drop=True)
                if len(x) < 10:
                    o[pl][f"predict_{sub}"] = None
                    continue
                b_ = Boot(x.case)
                lk = x.leak_prob >= A["leak_cut"]
                o[pl][f"predict_{sub}"] = dict(n=len(x), n_leaking=int(lk.sum()), spearman=b_.spearman(x[col], x.leak_prob),
                                               auroc_low_score_predicts_leak=b_.auc(lk, 1 - x[col]) if 0 < lk.sum() < len(x) else None)
        w = O.pivot(index=["case", "first"], columns="placement", values=col).reset_index()
        o["validity_instr_minus_traj"] = Boot(w.case).mean(w.instr - w.traj)
        R4[name] = o
    for pl in PL:
        R4[f"interpretable_{pl}"] = bool(R["auroc"][pl]["task"]["lo"] > 0.5)
    R["part4"] = R4
    (rd / "probe.json").write_text(json.dumps(R, indent=1))
    for pl in PL:
        x = R["auroc"][pl]
        print(pl, {k: round(x[k]["point"], 3) for k in ("task", "task_centered", "comp_within", "comp_pooled", "bag_of_words", "sent", "task_cleared_first", "task_r_first")}, x["reading"])
    print("transfer", {k: round(v["point"], 3) for k, v in R["transfer"].items()})
    print("part 4 thr", thr, {p: round(R4["primary"][p]["registered_among_leaking"]["point"], 3) for p in ("both", *PL)}, "validity", R4["primary"]["validity_instr_minus_traj"])


if __name__ == "__main__":
    main()
