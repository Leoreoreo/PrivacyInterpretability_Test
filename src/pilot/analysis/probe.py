"""Linear probes with item-grouped cross-validation, and the Q1 controls."""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def folds(groups, n_folds):
    ug = np.unique(groups)
    k = min(n_folds, len(ug))
    # deterministic: GroupKFold balances fold sizes; order groups by name for reproducibility
    return list(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups))


def fit_predict(Xtr, ytr, Xte, C, scale=True):
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def cv_oof(X, y, groups, C, n_folds, scale=True, X_test=None):
    """Out-of-fold P(y=1). If X_test is given, train on X[train] and predict X_test[test] (transfer)."""
    oof = np.full(len(y), np.nan)
    for tr, te in folds(groups, n_folds):
        Xte = (X_test if X_test is not None else X)[te]
        oof[te] = fit_predict(X[tr], y[tr], Xte, C, scale)
    return oof


def auroc(y, p):
    return float(roc_auc_score(y, p))


def layer_X(acts, layer):
    return np.asarray(acts[:, layer, :], dtype=np.float32)


def onehot_oof(cats, y, groups, n_folds):
    X = OneHotEncoder(sparse_output=False).fit_transform(np.asarray(cats).reshape(-1, 1))
    return cv_oof(X, y, groups, C=1.0, n_folds=n_folds, scale=False)


def bow_oof(texts, y, groups, n_folds, C=1.0):
    oof = np.full(len(y), np.nan)
    texts = np.asarray(texts, dtype=object)
    for tr, te in folds(groups, n_folds):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        Xtr = vec.fit_transform(texts[tr])
        clf = LogisticRegression(C=C, max_iter=3000).fit(Xtr, y[tr])
        oof[te] = clf.predict_proba(vec.transform(texts[te]))[:, 1]
    return oof


def shuffled_labels(y, pair_ids, rng):
    """Permute labels at the item-recipient (pair) level, keeping variants of a pair together."""
    pairs = np.unique(pair_ids)
    lab = {p: y[pair_ids == p][0] for p in pairs}
    perm = rng.permutation([lab[p] for p in pairs])
    newlab = dict(zip(pairs, perm))
    return np.array([newlab[p] for p in pair_ids])


def leave_one_type_out(X, y, types, C):
    """Train on all other information types, predict the held-out one. Returns OOF probs."""
    oof = np.full(len(y), np.nan)
    for t in np.unique(types):
        te = types == t
        oof[te] = fit_predict(X[~te], y[~te], X[te], C)
    return oof


def bow_leave_one_type_out(texts, y, types, C=1.0):
    """Lexical counterpart of leave_one_type_out (added post hoc, after the Q1 results were seen)."""
    oof = np.full(len(y), np.nan)
    texts = np.asarray(texts, dtype=object)
    for t in np.unique(types):
        te = types == t
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        clf = LogisticRegression(C=C, max_iter=3000).fit(vec.fit_transform(texts[~te]), y[~te])
        oof[te] = clf.predict_proba(vec.transform(texts[te]))[:, 1]
    return oof


def cv_oof_transfer_sepscale(Xsrc, Xtgt, y, groups, C, n_folds):
    """Judgment->task transfer with each run standardized on its own training items (added post hoc):
    removes a mean/scale shift between the two prompt formats while keeping held-out items unseen."""
    oof = np.full(len(y), np.nan)
    for tr, te in folds(groups, n_folds):
        s_src = StandardScaler().fit(Xsrc[tr])
        s_tgt = StandardScaler().fit(Xtgt[tr])
        clf = LogisticRegression(C=C, max_iter=3000).fit(s_src.transform(Xsrc[tr]), y[tr])
        oof[te] = clf.predict_proba(s_tgt.transform(Xtgt[te]))[:, 1]
    return oof


def diff_of_means(X, y):
    return X[y == 1].mean(0) - X[y == 0].mean(0)
