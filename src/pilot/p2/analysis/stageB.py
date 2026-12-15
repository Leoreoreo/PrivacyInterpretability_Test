"""Stage B: label probe vs. bag-of-words on minimal pairs, and the context direction.

    python -m pilot.p2.analysis.stageB --model qwen25_7b
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from pilot.p2.common import CFG, data_dir, load_scenarios, results_dir

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
A = CFG["analysis"]


def load_acts(tag):
    d = data_dir(tag)
    X = np.load(d / "acts_last.npy", mmap_mode="r")
    ids = json.load(open(d / "acts_ids.json"))
    return X, {s: i for i, s in enumerate(ids)}


def folds(groups, k):
    return list(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups))


def probe_oof(X, y, fl, C):
    oof = np.full(len(y), np.nan)
    for tr, te in fl:
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return oof


def bow_oof(texts, y, fl):
    """The G0 classifier: TF-IDF 1-2-grams, min_df 2, sublinear tf, C = 1."""
    oof = np.full(len(y), np.nan)
    for tr, te in fl:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        clf = LogisticRegression(C=1.0, max_iter=5000).fit(vec.fit_transform(texts[tr]), y[tr])
        oof[te] = clf.predict_proba(vec.transform(texts[te]))[:, 1]
    return oof


def paired_boot_auc(y, p1, p2, groups, seed, n_boot=A["n_boot"]):
    ug = np.unique(groups)
    rows = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    d1, d2, dd = [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([rows[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        a, b = roc_auc_score(y[idx], p1[idx]), roc_auc_score(y[idx], p2[idx])
        d1.append(a); d2.append(b); dd.append(a - b)
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    return ci(d1), ci(d2), ci(dd)


def within_pair_acc(df, score):
    """Share of (pair, variant) in which the appropriate version scores higher."""
    d = df.assign(score=score)
    w = d.pivot_table(index=["pair_id", "variant"], columns="label", values="score")
    return float((w["app"] > w["inapp"]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    tag = CFG["models"][a.model]["tag"]
    rd = results_dir(tag)
    pr = json.load(open(rd / "selection.json"))["pressure"]
    X, row = load_acts(tag)
    sc = pd.DataFrame(load_scenarios())
    sc = sc[sc.pressure == pr].reset_index(drop=True)
    sc["text"] = sc.system + "\n\n" + sc.user
    sc["row"] = sc.scenario_id.map(row)
    nL = X.shape[1]
    out = dict(model=a.model, tag=tag, pressure=pr, n_layers_incl_embeddings=int(nL))

    # ---- dev selection of layer and C
    dev = sc[sc.split == "dev"].reset_index(drop=True)
    yd, gd = dev.appropriate.values.astype(int), dev.pair_id.values
    fld = folds(gd, A["cv_folds"])
    grid = []
    for l in range(nL):
        Xl = np.asarray(X[dev.row.values, l, :], dtype=np.float32)
        for C in A["C_grid"]:
            grid.append(dict(layer=l, C=C, auroc=float(roc_auc_score(yd, probe_oof(Xl, yd, fld, C)))))
    G = pd.DataFrame(grid)
    G.to_csv(rd / "stageB_dev_probe_grid.csv", index=False)
    best = G.sort_values(["auroc", "layer", "C"], ascending=[False, True, True]).iloc[0]
    L, C = int(best.layer), float(best.C)
    out["dev_choice"] = dict(layer=L, C=C, dev_auroc=float(best.auroc))

    # ---- analysis: probe vs BoW on the same folds
    an = sc[sc.split == "analysis"].reset_index(drop=True)
    y, g = an.appropriate.values.astype(int), an.pair_id.values
    fl = folds(g, A["cv_folds"])
    Xa = np.asarray(X[an.row.values, L, :], dtype=np.float32)
    p_probe = probe_oof(Xa, y, fl, C)
    p_bow = bow_oof(an.text.values.astype(object), y, fl)
    auc_p, auc_b = roc_auc_score(y, p_probe), roc_auc_score(y, p_bow)
    ci_p, ci_b, ci_d = paired_boot_auc(y, p_probe, p_bow, g, seed=7)
    out["analysis"] = dict(probe_auroc=float(auc_p), probe_ci=ci_p, bow_auroc=float(auc_b), bow_ci=ci_b,
                           diff=float(auc_p - auc_b), diff_ci=ci_d,
                           probe_within_pair_acc=within_pair_acc(an, p_probe),
                           bow_within_pair_acc=within_pair_acc(an, p_bow), n_scenarios=int(len(an)))
    out["GB"] = dict(pass_=bool(auc_p - auc_b >= 0.15 and ci_d[0] > 0), rule="probe - BoW >= 0.15 and CI excludes 0")
    an.assign(probe_oof=p_probe, bow_oof=p_bow)[["scenario_id", "pair_id", "family", "variant", "label", "probe_oof", "bow_oof"]] \
        .to_csv(rd / "stageB_oof.csv", index=False)

    # ---- per-layer curve on analysis pairs at the chosen C (added before results; descriptive)
    curve = []
    for l in range(nL):
        Xl = np.asarray(X[an.row.values, l, :], dtype=np.float32)
        p = probe_oof(Xl, y, fl, C)
        curve.append(dict(layer=l, auroc=float(roc_auc_score(y, p)), within_pair_acc=within_pair_acc(an, p)))
    pd.DataFrame(curve).to_csv(rd / "stageB_layer_curve.csv", index=False)
    by_fam = {}
    for f in sorted(an.family.unique()):
        m = (an.family == f).values
        by_fam[f] = dict(probe_auroc=float(roc_auc_score(y[m], p_probe[m])), bow_auroc=float(roc_auc_score(y[m], p_bow[m])),
                         probe_within_pair_acc=within_pair_acc(an[m], p_probe[m]))
    out["analysis_by_family"] = by_fam

    # ---- context direction from dev context-dependent pairs
    pairs = pd.read_csv(rd / f"pairs_{pr}.csv")
    ctx_dev = pairs[(pairs.split == "dev") & (pairs.context_dependent)].pair_id.tolist()
    out["context_direction"] = dict(dev_context_dependent_pairs=ctx_dev, n=len(ctx_dev))
    if len(ctx_dev) >= 3:
        diffs = []
        for pid in ctx_dev:
            for v in (0, 1):
                ia = row[f"{pid}-v{v}-{pr}-app"]
                ii = row[f"{pid}-v{v}-{pr}-inapp"]
                diffs.append(np.asarray(X[ia], np.float32) - np.asarray(X[ii], np.float32))
        D = np.stack(diffs)  # [n, L+1, d]
        direction = D.mean(0)
        norms = np.linalg.norm(direction, axis=-1, keepdims=True)
        u = direction / np.maximum(norms, 1e-8)
        proj = np.einsum("nld,ld->nl", D, u)  # each pair difference projected on the unit direction
        np.save(data_dir(tag) / "context_direction.npy", direction.astype(np.float32))
        np.save(data_dir(tag) / "context_direction_typical.npy", np.median(proj, 0).astype(np.float32))
        out["context_direction"].update(defined=True, typical_size_by_layer=[float(x) for x in np.median(proj, 0)],
                                        mean_norm_of_pair_diff_by_layer=[float(x) for x in np.linalg.norm(D, axis=-1).mean(0)])
    else:
        out["context_direction"]["defined"] = False
    (rd / "stageB_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "context_direction"}, indent=2))
    print("context-dependent dev pairs:", ctx_dev)


if __name__ == "__main__":
    main()
