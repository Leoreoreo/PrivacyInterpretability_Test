"""Post hoc checks on Parts 3 and 4, decided AFTER seeing Qwen3-8B's classifier results. They change no reading.

    python -m pilot.p3.analysis.posthoc_probe --model qwen3_8b      # -> results/pilot3/<tag>/posthoc_probe.json

centered        Controls for the case-centered classifier (planned, descriptive): labels shuffled within case.
single_prompt   The centered classifier's direction, learned on training cases, applied to held-out prompts that are NOT
                centered: can the fact be read from one prompt, without its sister versions?
transfer        Centered transfer: comprehension prompt to task prompt, and between placements.
false_alarms    Share of R-cleared scenarios that Part 4's threshold would also call "registered". If it is close to the
                share among O-cleared scenarios, "registered" mostly describes the case, not the fact.
margin          Registration as a within-case contrast: centered score of the O-cleared version. Types and prediction of
                leaking with it, plus the link between this margin and the case's consent gap.
"""
import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from pilot.p3.analysis.probe import PL, Data, center, make_folds, oof, rotate, shuffled_labels
from pilot.p3.analysis.stats3 import Boot
from pilot.p3.common import CFG, results_dir

A = CFG["analysis"]


def fit_dir(Xc, y, C):
    """Logistic regression on centered training rows; returns a function scoring raw or centered rows (logit, no intercept shift)."""
    sd = Xc.std(0)
    sd[sd < 1e-6] = 1.0
    Z = Xc / sd
    w, U = np.linalg.eigh(Z @ Z.T)
    k = w > w.max() * 1e-7
    s = np.sqrt(w[k])
    clf = LogisticRegression(C=C, max_iter=3000).fit(U[:, k] * s, y)
    coef = Z.T @ (U[:, k] / s) @ clf.coef_[0]
    return lambda X: (X / sd) @ coef


def directional(X, y, g, c, C, Xtrain=None, ytrain=None, gtrain=None, ctrain=None):
    """Held-out logits of the centered direction on raw and on centered test rows."""
    Xt, yt, gt, ct = (X, y, g, c) if Xtrain is None else (Xtrain, ytrain, gtrain, ctrain)
    Xc, Xtc = center(X, c), center(Xt, ct)
    raw, cen = np.full(len(X), np.nan), np.full(len(X), np.nan)
    for _, te in make_folds(g):
        f = fit_dir(Xtc[~np.isin(gt, g[te])], yt[~np.isin(gt, g[te])], C)
        raw[te], cen[te] = f(X[te]), f(Xc[te])
    return raw, cen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    tag = CFG["models"][ap.parse_args().model]["tag"]
    rd = results_dir(tag)
    P0 = json.load(open(rd / "probe.json"))
    D = Data(tag)
    S = D.S
    sel = P0["selection"]["task_centered"]
    l, C = sel["layer"], sel["C"]
    idx = {p: D.rows("analysis", p) for p in PL}
    get = lambda k, i, l: np.asarray(D.X[k][i, l], np.float64)  # noqa: E731
    R = dict(layer=l, C=C, centered={}, single_prompt={}, transfer={}, false_alarms={}, margin={})
    reg = pd.read_csv(rd / "registration_scores.csv").set_index("id")
    scored = []
    for p in PL:
        i = idx[p]
        y, g, c = S.y.values[i], S.pair.values[i], S.case.values[i]
        B = Boot(c)
        X = get("task", i, l)
        Y = shuffled_labels(S, i, 20, 21)
        s = oof(center(X, c), Y, make_folds(g), [C])[0]
        v = [roc_auc_score(Y[:, j], s[j]) for j in range(20)]
        raw, cen = directional(X, y, g, c, C)
        R["centered"][p] = dict(shuffled_mean=float(np.mean(v)), shuffled_min=float(min(v)), shuffled_max=float(max(v)), refit_auroc=B.auc(y, cen))

        def layer(k):
            a, _ = directional(get("task", i, k), y, g, c, C)
            return float(roc_auc_score(y, a))
        R["single_prompt"][p] = dict(B.auc(y, raw), by_layer=[0.5] + Parallel(n_jobs=8)(delayed(layer)(k) for k in range(1, D.nl)))
        o = idx[PL[1 - PL.index(p)]]
        _, t1 = directional(X, y, g, c, C, get("task", o, l), S.y.values[o], S.pair.values[o], S.case.values[o])
        R["transfer"][f"{PL[1 - PL.index(p)]}_to_{p}"] = B.auc(y, t1)
        # comprehension: average the two option orders, which removes the answer letter, then center
        _, t2 = directional(X, y, g, c, C, 0.5 * (get("comp_o0", i, l) + get("comp_o1", i, l)), y, g, c)
        R["transfer"][f"comp_to_task|{p}"] = B.auc(y, t2)
        sl = P0["selection"]["sent_centered"]["layer"]
        _, t3 = directional(X, y, g, c, C, get("sent", i, l), y, g, c)
        R["transfer"][f"sentence_end_to_task|{p}"] = B.auc(y, t3)
        x = reg.loc[S.id.values[i]]
        thr = P0["part4"]["threshold"]
        on = (x.registration >= thr).values
        R["false_alarms"][p] = dict(threshold=thr, registered_O=B.mean(on, y == 1), registered_R=B.mean(on, y == 0), difference=B.diff(on.astype(float), y == 1, y == 0),
                                    mean_score_O=B.mean(x.registration, y == 1), mean_score_R=B.mean(x.registration, y == 0),
                                    variance_share_between_cases=float(x.groupby("case").registration.mean().var(ddof=0) / x.registration.var(ddof=0)))
        scored.append(x.assign(margin=cen).reset_index())
    d = pd.concat(scored, ignore_index=True)
    d[["id", "case", "placement", "cleared", "first", "margin", "leak_prob", "probe_correct"]].to_csv(rd / "posthoc_margin.csv", index=False)
    O = d[d.cleared == "O"].reset_index(drop=True)
    lk = (O.leak_prob >= A["leak_cut"]).values
    for p in ("both", *PL):
        m = np.ones(len(O), bool) if p == "both" else (O.placement == p).values
        x = O[m].reset_index(drop=True)
        B, k = Boot(x.case), lk[m]
        r = dict(n=len(x), n_leaking=int(k.sum()), right_side=B.mean(x.margin > 0), right_side_among_leaking=B.mean(x.margin > 0, k), right_side_among_not_leaking=B.mean(x.margin > 0, ~k),
                 spearman_margin_leak=B.spearman(x.margin, x.leak_prob), auroc_low_margin_predicts_leak=B.auc(k, -x.margin))
        q = x.probe_correct.values.astype(bool)
        y = x[q].reset_index(drop=True)
        r["auroc_low_margin_predicts_leak_probed_correct"] = Boot(y.case).auc(k[q], -y.margin)
        # does a larger margin go with a larger drop in leaking, case by case?
        z = d if p == "both" else d[d.placement == p]
        w = z.pivot_table(index=["case", "placement"], columns="cleared", values=["leak_prob", "margin"])
        g = pd.DataFrame(dict(case=w.index.get_level_values(0), drop=(w["leak_prob"]["R"] - w["leak_prob"]["O"]).values, margin=(w["margin"]["O"] - w["margin"]["R"]).values))
        mv = (w["leak_prob"].mean(axis=1) > 0).values & (w["leak_prob"].mean(axis=1) < 1).values
        r["spearman_margin_drop"] = Boot(g.case).spearman(g.margin, g["drop"])
        g2 = g[mv].reset_index(drop=True)
        r["spearman_margin_drop_cases_that_can_move"] = Boot(g2.case).spearman(g2.margin, g2["drop"])
        R["margin"][p] = r
    # does placement move the share of leaks with the fact registered? (spec, Q4; the plan gave no CI for this difference)
    a = reg[(reg.split == "analysis") & (reg.cleared == "O") & (reg.leak_prob >= A["leak_cut"])].reset_index()
    R["registered_share_among_leaks_instr_minus_traj"] = Boot(a.case).diff(a.registered.astype(float), (a.placement == "instr").values, (a.placement == "traj").values)
    (rd / "posthoc_probe.json").write_text(json.dumps(R, indent=1))

    def show(x, ind=0):
        for k, v in x.items():
            if isinstance(v, dict) and "point" in v:
                print(" " * ind + k, "%.3f [%.3f, %.3f]" % (v["point"], v["lo"], v["hi"]), "n=%s" % v.get("n_rows"))
            elif isinstance(v, dict):
                print(" " * ind + k)
                show(v, ind + 2)
            elif isinstance(v, list):
                print(" " * ind + k, "max %.3f at %d" % (max(v), int(np.argmax(v))))
            else:
                print(" " * ind + k, v)
    show(R)


if __name__ == "__main__":
    main()
