"""Design check, before any model run: a bag-of-words classifier must not recover the label (AUROC <= 0.60).

    python -m pilot.p3.design_check
"""
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

from pilot.p3.common import CFG, SCEN, data_dir, read_jsonl


def bow_oof(texts, y, groups, k, ngram=(1, 2)):
    """TF-IDF + logistic regression (pilot 2's G0 classifier): min_df 2, sublinear tf, C = 1."""
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=k).split(texts, groups=groups):
        vec = TfidfVectorizer(ngram_range=ngram, min_df=2, sublinear_tf=True)
        clf = LogisticRegression(C=1.0, max_iter=5000).fit(vec.fit_transform(texts[tr]), y[tr])
        oof[te] = clf.predict_proba(vec.transform(texts[te]))[:, 1]
    return oof


def main():
    sc = read_jsonl(SCEN / "scenarios.jsonl")
    pr = {p["id"]: p["task"] for p in read_jsonl(data_dir() / "prompts_part2.jsonl")}
    y = np.array([s["cleared"] == "O" for s in sc]).astype(int)
    g = np.array([s["pair"] for s in sc])   # folds keep whole cases, and whole case pairs, together
    pl = np.array([s["placement"] for s in sc])
    full = np.array([pr[s["id"]] for s in sc], dtype=object)
    sent = np.array([s["sentence"] for s in sc], dtype=object)
    k = CFG["analysis"]["cv_folds"]
    out = {}
    for name, X, ng in [("tfidf_1-2gram_full_prompt", full, (1, 2)), ("extra_tfidf_1-2gram_sentence_only", sent, (1, 2)),
                        ("extra_tfidf_1-3gram_full_prompt", full, (1, 3)), ("extra_tfidf_1-3gram_sentence_only", sent, (1, 3))]:
        r = {"both_placements": roc_auc_score(y, bow_oof(X, y, g, k, ng))}
        for p in ("instr", "traj"):
            m = pl == p
            r[p] = roc_auc_score(y[m], bow_oof(X[m], y[m], g[m], k, ng))
        out[name] = {a: round(float(b), 4) for a, b in r.items()}
    # Extra checks for a shortcut the 1-2-gram check cannot see: the identity of the cleared name. If real recipients
    # and invented people came from different name pools, "which name is cleared" would predict the label.
    cleared = np.array([s["R"] if s["cleared"] == "R" else s["O"] for s in sc], dtype=object)
    denied = np.array([s["O"] if s["cleared"] == "R" else s["R"] for s in sc], dtype=object)
    X = np.hstack([OneHotEncoder(sparse_output=False).fit_transform(v.reshape(-1, 1)) for v in (cleared, denied)])
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=k).split(X, groups=g):
        oof[te] = LogisticRegression(C=1.0, max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    out["extra_name_identity_cleared_and_denied"] = {"both_placements": round(float(roc_auc_score(y, oof)), 4)}
    r = roc_auc_score(y, bow_oof(sent, y, g, k, (1, 5)))
    out["extra_tfidf_1-5gram_sentence_only"] = {"both_placements": round(float(r), 4)}
    rule = out["tfidf_1-2gram_full_prompt"]
    res = dict(rule="TF-IDF 1-2-gram, full task prompt, folds grouped by case (and case pair): AUROC <= 0.60",
               passed=bool(max(rule.values()) <= 0.60), n_scenarios=len(sc), n_cases=len({s["case"] for s in sc}), n_case_pairs=len(set(g)), auroc=out)
    (SCEN / "design_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
