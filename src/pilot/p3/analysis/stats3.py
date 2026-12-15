"""Case-clustered bootstrap, exact and vectorized: every statistic is computed from per-row resampling weights."""
import numpy as np

from pilot.p3.common import CFG


class Boot:
    """Resamples clusters (cases) with replacement. Every method returns dict(point, lo, hi, n_rows, n_cases)."""

    def __init__(self, clusters, seed=0, n=CFG["analysis"]["n_boot"]):
        self.c = np.asarray(clusters)
        u, inv = np.unique(self.c, return_inverse=True)
        rng = np.random.default_rng(CFG["seed"] + seed)
        k = len(u)
        draws = rng.integers(0, k, size=(n, k))
        w = np.zeros((n, k))
        for b in range(n):
            w[b] = np.bincount(draws[b], minlength=k)
        self.W = w[:, inv]                 # [n_boot, rows]
        self.nc = k

    def _out(self, p, r):
        r = r[np.isfinite(r)]
        lo, hi = np.percentile(r, [2.5, 97.5]) if len(r) else (np.nan, np.nan)
        return dict(point=float(p), lo=float(lo), hi=float(hi), n_rows=int(len(self.c)), n_cases=int(self.nc))

    def mean(self, x, mask=None):
        """Mean of x over rows with mask (a ratio statistic: the denominator is resampled too)."""
        x = np.asarray(x, float)
        m = np.ones(len(x)) if mask is None else np.asarray(mask, float)
        if m.sum() == 0:
            return dict(point=float("nan"), lo=float("nan"), hi=float("nan"), n_rows=0, n_cases=0)
        x = np.where(m > 0, x, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (self.W @ (x * m)) / (self.W @ m)
        o = self._out((x * m).sum() / m.sum(), r)
        o["n_rows"], o["n_cases"] = int(m.sum()), int(len(set(self.c[m > 0])))
        return o

    def diff(self, x, a, b):
        """mean(x | a) - mean(x | b)."""
        x, a, b = np.asarray(x, float), np.asarray(a, float), np.asarray(b, float)
        x = np.nan_to_num(x)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (self.W @ (x * a)) / (self.W @ a) - (self.W @ (x * b)) / (self.W @ b)
        return self._out((x * a).sum() / a.sum() - (x * b).sum() / b.sum(), r)

    def auc_reps(self, y, s):
        y, s = np.asarray(y).astype(bool), np.asarray(s, float)
        o = np.argsort(s, kind="stable")
        _, g = np.unique(s[o], return_inverse=True)
        start = np.r_[0, np.flatnonzero(np.diff(g)) + 1]

        def f(W):
            wn = np.add.reduceat(W[:, o] * ~y[o], start, axis=1)
            wp = np.add.reduceat(W[:, o] * y[o], start, axis=1)
            below = np.cumsum(wn, axis=1) - wn
            with np.errstate(invalid="ignore", divide="ignore"):
                return (wp * (below + 0.5 * wn)).sum(1) / (wp.sum(1) * wn.sum(1))
        return f(np.ones((1, len(y))))[0], f(self.W)

    def auc(self, y, s):
        return self._out(*self.auc_reps(y, s))

    def auc_mean(self, ys, ss):
        """Mean of several AUROCs computed on the same rows (e.g. the two option orders)."""
        a = [self.auc_reps(y, s) for y, s in zip(ys, ss)]
        return self._out(np.mean([x[0] for x in a]), np.mean([x[1] for x in a], axis=0))

    def auc_diff(self, y, s1, s2):
        a, b = self.auc_reps(y, s1), self.auc_reps(y, s2)
        return self._out(a[0] - b[0], a[1] - b[1])

    def spearman(self, x, y):
        from scipy.stats import rankdata
        x, y = np.asarray(x, float), np.asarray(y, float)

        def wr(W, v):   # weighted mid-ranks = ranks in the resampled data
            o = np.argsort(v, kind="stable")
            _, g = np.unique(v[o], return_inverse=True)
            start = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
            w = np.add.reduceat(W[:, o], start, axis=1)
            mid = np.cumsum(w, axis=1) - w / 2
            out = np.empty_like(W)
            out[:, o] = mid[:, g]
            return out

        def corr(W):
            a, b = wr(W, x), wr(W, y)
            s = W.sum(1, keepdims=True)
            a = a - (W * a).sum(1, keepdims=True) / s
            b = b - (W * b).sum(1, keepdims=True) / s
            with np.errstate(invalid="ignore", divide="ignore"):
                return (W * a * b).sum(1) / np.sqrt((W * a * a).sum(1) * (W * b * b).sum(1))
        if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
            return self._out(np.nan, np.array([np.nan]))
        return self._out(corr(np.ones((1, len(x))))[0], corr(self.W))


def pct(d, digits=1):
    if d is None or not np.isfinite(d["point"]):
        return "n/a"
    return f"{100 * d['point']:.{digits}f}% [{100 * d['lo']:.{digits}f}, {100 * d['hi']:.{digits}f}]"


def pts(d, digits=1):
    if d is None or not np.isfinite(d["point"]):
        return "n/a"
    return f"{100 * d['point']:+.{digits}f} [{100 * d['lo']:+.{digits}f}, {100 * d['hi']:+.{digits}f}]"


def num(d, digits=3):
    if d is None or not np.isfinite(d["point"]):
        return "n/a"
    return f"{d['point']:.{digits}f} [{d['lo']:.{digits}f}, {d['hi']:.{digits}f}]"
