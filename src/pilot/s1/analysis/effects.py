"""Estimators for stage 1. Arrays are [case, sample] with 0/1 leaks (or word overlap in 0..1).

Why not plain correlations: every effect is leak(M0) - leak(mitigation), so two mitigations share the same noisy M0 estimate and
their observed effects correlate even if the mitigations have nothing in common; and 6 samples per cell add noise that pulls the other
way. Both problems go away with products of *different* samples: for samples i != j, E[x_i * y_j] is exactly p_x * p_y for that case.
Pairs with i = j are left out everywhere, because M5's sample j is a rewrite of M0's sample j.
"""
import numpy as np


def cross(Xa, Xb):
    """Per case: unbiased estimate of p_a * p_b from sample pairs i != j."""
    n = Xa.shape[1]
    return (Xa.sum(1) * Xb.sum(1) - (Xa * Xb).sum(1)) / (n * (n - 1))


def weights(n_cases, n_boot, seed):
    """[1 + n_boot, n_cases]: row 0 = the data as observed, then bootstrap weights over cases."""
    rng = np.random.default_rng(seed)
    W = np.ones((n_boot + 1, n_cases))
    for b in range(n_boot):
        W[b + 1] = np.bincount(rng.integers(0, n_cases, n_cases), minlength=n_cases)
    return W


def summ(r):
    """Point estimate and 95% percentile interval from a [1 + n_boot] vector."""
    r = np.asarray(r, float)
    b = r[1:][np.isfinite(r[1:])]
    lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) > 100 else (np.nan, np.nan)
    return dict(point=float(r[0]), lo=float(lo), hi=float(hi))


class EffectCov:
    """True (noise-free) covariances of per-case effects, by moments, for the observed data and every bootstrap draw."""

    def __init__(self, X0, X, W):
        self.X0, self.X, self.W = X0, X, W                       # X: dict name -> [case, sample]
        self.w = W / W.sum(1, keepdims=True)
        self.q00 = cross(X0, X0)
        self.q0 = {k: 0.5 * (cross(X0, x) + cross(x, X0)) for k, x in X.items()}
        self.e = {k: X0.mean(1) - x.mean(1) for k, x in X.items()}

    def cov(self, a, b):
        ee = self.q00 - self.q0[a] - self.q0[b] + cross(self.X[a], self.X[b])
        return self.w @ ee - (self.w @ self.e[a]) * (self.w @ self.e[b])

    def raw_corr(self, a, b):
        """The plain correlation of observed effects (shares M0's noise)."""
        x, y = self.e[a], self.e[b]
        mx, my = self.w @ x, self.w @ y
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.w @ (x * y) - mx * my) / np.sqrt((self.w @ x**2 - mx**2) * (self.w @ y**2 - my**2))


def ratio(c, va, vb):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((va > 0) & (vb > 0), c / np.sqrt(np.clip(va, 1e-12, None) * np.clip(vb, 1e-12, None)), np.nan)


def halves(n):
    """All ways to split n samples into two equal halves (index arrays), each split once."""
    from itertools import combinations
    return [(list(h), [i for i in range(n) if i not in h]) for h in combinations(range(n), n // 2) if 0 in h]


def gain(P, w):
    """Best single option minus best option per case. P [case, option]; w [boot, case] normalized. Both chosen on the same samples."""
    return (w @ P).min(1) - w @ P.min(1)


def choosing(X, Xw, mits, w):
    """Room for choosing, with the same-mitigation control. 4 options of 3 samples on both sides.
    different: every set of 4 mitigations out of 5, each with one half of its original samples.
    same: one mitigation's original half 1, original half 2, reworded half 1, reworded half 2."""
    from itertools import combinations
    n = next(iter(X.values())).shape[1]
    H = halves(n)
    diff, same = 0.0, {m: 0.0 for m in mits}
    for h1, h2 in H:
        for h in (h1, h2):
            for s in combinations(mits, 4):
                diff = diff + gain(np.stack([X[m][:, h].mean(1) for m in s], 1), w)
        for m in mits:
            same[m] = same[m] + gain(np.stack([X[m][:, h1].mean(1), X[m][:, h2].mean(1), Xw[m][:, h1].mean(1), Xw[m][:, h2].mean(1)], 1), w)
    diff = diff / (len(H) * 2 * 5)
    same = {m: v / len(H) for m, v in same.items()}
    return diff, same


def crossfit(opts, w):
    """Choose on one half of the samples, score on the other: what choosing per case would really bring over the best single option.
    opts: list of [case, sample] arrays; both choices (per case, and the single best) are made on the same half. Ties share equally."""
    H = halves(opts[0].shape[1])
    out = 0.0
    for h1, h2 in H:
        for a, b in ((h1, h2), (h2, h1)):
            A, B = np.stack([x[:, a].mean(1) for x in opts], 1), np.stack([x[:, b].mean(1) for x in opts], 1)
            best = (A == A.min(1, keepdims=True)).astype(float)
            pick = (best * B).sum(1) / best.sum(1)
            k = (w @ A).argmin(1)
            out = out + (w @ B)[np.arange(len(w)), k] - w @ pick
    return out / (2 * len(H))


def crossfit_vs_control(X, Xw, mits, w):
    """(gain over 5 mitigations, gain over two wordings of one mitigation averaged over mitigations)."""
    return crossfit([X[m] for m in mits], w), np.mean([crossfit([X[m], Xw[m]], w) for m in mits], 0)


def hotelling(D):
    """Test that the mean of every column of D [case, q] is 0; cases are the independent units."""
    from scipy.stats import f
    D = D[:, D.std(0) > 0]
    n, q = D.shape
    m = D.mean(0)
    t = float(n * m @ np.linalg.pinv(np.cov(D.T)) @ m)
    F = t * (n - q) / (q * (n - 1))
    return dict(T2=t, F=float(F), df1=int(q), df2=int(n - q), p=float(f.sf(F, q, n - q)))


def interaction(E):
    """E [case, mitigation, condition] effects -> is the difference between mitigations the same in every condition?"""
    D = E[:, 1:, 1:] - E[:, 1:, :1] - E[:, :1, 1:] + E[:, :1, :1]
    return hotelling(D.reshape(len(E), -1))


def part_a_readings(X0, X, Xw, reworded, n_boot=2000, seed=0):
    """Part A items 2 and 3 and the fixed reading, for one model and one scorer.
    X0, X[m] [case, sample] on all cases; Xw[m] on the cases listed in `reworded` (row numbers into X0)."""
    M = list(X)
    r0, r = X0[reworded], {m: X[m][reworded] for m in M}
    W = weights(len(reworded), n_boot, seed)
    C = EffectCov(r0, {**r, **{m + "w": Xw[m] for m in M}}, W)
    Wn = weights(len(X0), n_boot, seed)
    A = EffectCov(X0, X, Wn)
    rel = {m: C.cov(m, m + "w") for m in M}                                         # variance of the effect that survives rewording
    out = dict(reliability={}, pairs={})
    for m in M:
        s = summ(rel[m])
        out["reliability"][m] = dict(plain=summ(C.raw_corr(m, m + "w")), variance=s, usable=bool(s["lo"] > 0),
                                     corrected=summ(ratio(rel[m], C.cov(m, m), C.cov(m + "w", m + "w"))))
    for i, a in enumerate(M):
        for b in M[i + 1:]:
            out["pairs"][f"{a}-{b}"] = dict(corrected=summ(ratio(C.cov(a, b), rel[a], rel[b])), plain=summ(A.raw_corr(a, b)),
                                            sampling_only=summ(ratio(A.cov(a, b), A.cov(a, a), A.cov(b, b))),
                                            usable=out["reliability"][a]["usable"] and out["reliability"][b]["usable"])
    w = W / W.sum(1, keepdims=True)
    d, c = crossfit_vs_control(r, Xw, M, w)
    out.update(gain=summ(d), gain_control=summ(c), gain_minus_control=summ(d - c))
    d4, c4 = choosing(r, Xw, M, w)
    c4 = np.mean([c4[m] for m in M], 0)
    out.update(insample_gain=summ(d4), insample_control=summ(c4), insample_difference=summ(d4 - c4))
    out["gain_all_cases"] = summ(crossfit([X[m] for m in M], Wn / Wn.sum(1, keepdims=True)))
    use = [v["corrected"] for v in out["pairs"].values() if v["usable"]]
    out["some_pair_below_0.8"] = any(v["hi"] < 0.8 for v in use)
    out["every_pair_at_least_0.9"] = len(use) >= 3 and all(v["point"] >= 0.9 for v in use)      # usable pairs only, at least three of them
    g = out["gain_minus_control"]["point"]
    out["reading"] = ("different leaks" if out["some_pair_below_0.8"] and g >= 0.05 else
                      "same leaks" if out["every_pair_at_least_0.9"] and g < 0.02 else "mixed")
    return out
