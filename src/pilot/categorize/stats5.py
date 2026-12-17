"""Estimators and tests of step 5. Arrays only; no file is opened here. eff: [cases, 5] effects (M0 minus mitigation) for M1 to M5."""
import numpy as np

from pilot.categorize.common import CFG

M = ("M1", "M2", "M3", "M4", "M5")
DNK, KNA, ACT = "does not know", "knows, not active", "active"
HELM = np.linalg.qr(np.column_stack([np.ones(5), np.eye(5)[:, :4]]))[0][:, 1:]          # orthonormal contrasts between the 5 mitigations


def resid(X):
    return np.eye(len(X)) - X @ np.linalg.pinv(X)


def pillai(Y, Rr, Rf):
    """Pillai's trace for the terms that are in the full but not in the reduced model."""
    T, E = Y.T @ Rr @ Y, Y.T @ Rf @ Y
    return float(np.trace(np.linalg.solve(T, T - E)))


def perm_test(Y, Xr, Xf, n=CFG["n_perm"], seed=0):
    """Freedman-Lane permutation test. Y [cases, p]; one column = an ordinary F-type test."""
    Y = np.asarray(Y, float).reshape(len(Y), -1)
    Rr, Rf = resid(Xr), resid(Xf)
    t0 = pillai(Y, Rr, Rf)
    e = Rr @ Y
    rng = np.random.default_rng(CFG["seed"] + seed)
    c = sum(pillai(e[rng.permutation(len(e))], Rr, Rf) >= t0 - 1e-12 for _ in range(n))
    return dict(pillai=t0, p=(c + 1) / (n + 1), n=len(Y), df=int(Y.shape[1] * (np.linalg.matrix_rank(Xf) - np.linalg.matrix_rank(Xr))))


def pillai_f(Y, Xr, Xf):
    """F approximation, for simulations only."""
    from scipy.stats import f
    n, p, q = len(Y), Y.shape[1], np.linalg.matrix_rank(Xf) - np.linalg.matrix_rank(Xr)
    V, v = pillai(Y, resid(Xr), resid(Xf)), n - np.linalg.matrix_rank(Xf)
    s, m, nn = min(p, q), (abs(p - q) - 1) / 2, (v - p - 1) / 2
    F = (2 * nn + s + 1) / (2 * m + s + 1) * V / (s - V)
    return float(f.sf(F, s * (2 * m + s + 1), s * (2 * nn + s + 1)))


def design(cat, m0):
    """Reduced model: intercept and M0 leak probability. Full: plus category."""
    Xr = np.column_stack([np.ones(len(m0)), m0])
    u = [c for c in (DNK, KNA, ACT) if (cat == c).any()]
    return Xr, np.column_stack([Xr, *[(cat == c).astype(float) for c in u[1:]]])


def interaction(eff, cat, m0, **kw):
    Xr, Xf = design(cat, m0)
    return perm_test(eff @ HELM, Xr, Xf, **kw)


def common_shift(eff, cat, m0, **kw):
    Xr, Xf = design(cat, m0)
    return perm_test(eff.mean(1), Xr, Xf, seed=1, **kw)


def boot_idx(n, seed=0):
    return np.random.default_rng(CFG["seed"] + 500 + seed).integers(0, n, (CFG["n_boot"], n))


def ci(f, n, seed=0):
    r = np.array([f(i) for i in boot_idx(n, seed)], float)
    r = r[np.isfinite(r)]
    lo, hi = np.percentile(r, [2.5, 97.5]) if len(r) > CFG["n_boot"] / 2 else (np.nan, np.nan)
    return dict(point=float(f(np.arange(n))), lo=float(lo), hi=float(hi))


def cat_mean(x, cat, c, i):
    k = cat[i] == c
    return x[i][k].mean() if k.any() else np.nan


def contrast(x, cat, a, b, seed=0):
    """Mean of x in category a minus in category b."""
    return ci(lambda i: cat_mean(x, cat, a, i) - cat_mean(x, cat, b, i), len(x), seed)


def adjusted(x, cat, m0, a, b, seed=0):
    """The same difference with M0 leak probability as a covariate (least squares, cases of a and b)."""
    k = (cat == a) | (cat == b)
    x, g, z = x[k], (cat[k] == a).astype(float), m0[k]

    def f(i):
        X = np.column_stack([np.ones(len(i)), z[i], g[i]])
        return np.linalg.lstsq(X, x[i], rcond=None)[0][2] if 0 < g[i].sum() < len(i) else np.nan
    return ci(f, len(x), seed)


def slope(x, v, m0, seed=0):
    """Slope of x on v, adjusted for M0 leak probability."""
    def f(i):
        X = np.column_stack([np.ones(len(i)), m0[i], v[i]])
        return np.linalg.lstsq(X, x[i], rcond=None)[0][2] if np.ptp(v[i]) > 0 else np.nan
    return ci(f, len(x), seed)


def removed(m0, mm, seed=0):
    """Share of M0's leaks removed."""
    return ci(lambda i: 1 - mm[i].sum() / m0[i].sum() if m0[i].sum() > 0 else np.nan, len(m0), seed)


def removed_diff(m0, mm, cat, a, b, seed=0):
    def one(i, c):
        k = i[cat[i] == c]
        return 1 - mm[k].sum() / m0[k].sum() if len(k) and m0[k].sum() > 0 else np.nan
    return ci(lambda i: one(i, a) - one(i, b), len(m0), seed)


def predictions(eff, cat, big):
    """Pa, Pb, Pc on effects in points. big: categories with enough leaking cases."""
    e, P = {m: eff[:, j] for j, m in enumerate(M)}, {}
    both = KNA in big and ACT in big
    if both:
        P["Pa"] = dict(difference=contrast(e["M4"], cat, KNA, ACT, 1))
        P["Pa"]["holds"] = P["Pa"]["difference"]["lo"] > 0
        P["Pc"] = dict(difference=contrast(e["M3"] - e["M4"], cat, ACT, KNA, 2))
        P["Pc"]["holds"] = P["Pc"]["difference"]["lo"] > 0
    ks = [c for c in (KNA, ACT) if c in big]
    if DNK in big and ks:
        per = {f"{m} in '{c}' minus '{DNK}'": contrast(e[m], cat, c, DNK, 3) for c in ks for m in M}
        av = {c: contrast(eff.mean(1), cat, c, DNK, 4) for c in ks}
        P["Pb"] = dict(per_mitigation=per, average=av, all_smaller=all(v["point"] > 0 for v in per.values()), n_intervals_above_0=sum(v["lo"] > 0 for v in per.values()), complete=both)
        P["Pb"]["holds"] = P["Pb"]["all_smaller"] and all(v["lo"] > 0 for v in av.values())
    for k in P.values():
        k["holds"] = bool(k["holds"])
    return P


def reading(inter, P, big):
    """The reading fixed in the plan. None of the thresholds can be changed here."""
    missing = [c for c in (DNK, KNA, ACT) if c not in big]
    n = sum(P[k]["holds"] for k in P)
    rej = inter is not None and inter["p"] < 0.05
    if KNA in missing or ACT in missing:
        return dict(reading="cannot be decided", why=f"fewer than {CFG['min_cases']} leaking cases in: {', '.join(missing)}; Pa and Pc cannot be checked", interaction_rejects=rej, n_hold=n)
    r = "supported" if rej and n >= 2 else "not supported" if not rej and n == 0 else "in between"
    return dict(reading=r, why="", interaction_rejects=rej, n_hold=n)
