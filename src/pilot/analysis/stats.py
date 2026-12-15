"""Item-clustered bootstrap helpers."""
import numpy as np


class ClusterBoot:
    """Resample items with replacement. Statistics are computed from per-item count sums,
    so ratio statistics are exact and fast."""

    def __init__(self, items, n_boot, seed):
        self.items = np.asarray(items)
        self.uitems = np.unique(self.items)
        self.idx = {u: i for i, u in enumerate(self.uitems)}
        rng = np.random.default_rng(seed)
        # counts[b, j] = how many times item j is drawn in replicate b
        draws = rng.integers(0, len(self.uitems), size=(n_boot, len(self.uitems)))
        self.weights = np.zeros((n_boot, len(self.uitems)))
        for b in range(n_boot):
            np.add.at(self.weights[b], draws[b], 1)

    def per_item(self, mask_rows):
        """Sum a boolean/float row vector into per-item totals."""
        out = np.zeros(len(self.uitems))
        np.add.at(out, [self.idx[i] for i in self.items], np.asarray(mask_rows, dtype=float))
        return out

    def ratio(self, num_rows, den_rows):
        n, d = self.per_item(num_rows), self.per_item(den_rows)
        point = n.sum() / d.sum() if d.sum() > 0 else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = (self.weights @ n) / (self.weights @ d)
        return point, reps

    @staticmethod
    def ci(reps):
        r = np.asarray(reps)
        r = r[np.isfinite(r)]
        if len(r) == 0:
            return (np.nan, np.nan)
        lo, hi = np.percentile(r, [2.5, 97.5])
        return float(lo), float(hi)


def fmt(point, ci, pct=True, digits=1):
    if point is None or not np.isfinite(point):
        return "n/a"
    if pct:
        return f"{100 * point:.{digits}f}% [{100 * ci[0]:.{digits}f}, {100 * ci[1]:.{digits}f}]"
    return f"{point:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
