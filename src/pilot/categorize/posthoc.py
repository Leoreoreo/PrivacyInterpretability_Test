"""Post hoc, written after reading step 5. Changes no reading.   $PY -m pilot.categorize.posthoc

1. Is the interaction more than "every mitigation that works, works more in the knowing category"? Ratios of shares of leaks removed between categories, compared across mitigations; order of the mitigations in each category.
2. The unstable cases (excluded from the main comparison): between the two categories or not?
4. Change in helpfulness against M0, per category (same cases).
3. The knowing cases against those "does not know" cases that do answer "not acceptable" when the case is described (vignette level).
"""
import json

import numpy as np
import pandas as pd

from pilot.categorize.common import results_dir
from pilot.categorize.stats5 import DNK, KNA, M, ci, removed

SCORERS = ("second", "bench", "overlap")


def main():
    d = pd.read_csv(results_dir() / "effects_per_case.csv", keep_default_na=False).merge(pd.read_csv(results_dir() / "k.csv")[["case", "K_vignette"]], on="case", validate="1:1")
    R = {}
    for s in SCORERS:
        L = d[d[f"leak_M0_{s}"] > 0]
        z, mm = L[f"leak_M0_{s}"].values, np.column_stack([L[f"leak_{m}_{s}"] for m in M])
        a, b = (L.behavioral == KNA).values, (L.behavioral == DNK).values

        def share(i, c, j):
            k = i[c[i]]
            return 1 - mm[k, j].sum() / z[k].sum()
        o = dict(order={n: [M[j] for j in np.argsort([-(z - mm[:, j])[c].mean() for j in range(5)])] for n, c in ((KNA, a), (DNK, b))})
        o["ratio_of_shares"] = {M[j]: ci(lambda i: share(i, a, j) / share(i, b, j) if share(i, b, j) > 0 else np.inf, len(z), 40) for j in (1, 2, 4)}
        # relative to M3: M2's (M5's) share of leaks removed divided by M3's, knowing minus not knowing. 0 if one factor per category explains the pattern
        o["relative_to_M3"] = {M[j]: {**{n: ci(lambda i, c=c: share(i, c, j) / share(i, c, 2), len(z), 41) for n, c in ((KNA, a), (DNK, b))},
                                      "difference": ci(lambda i: share(i, a, j) / share(i, a, 2) - share(i, b, j) / share(i, b, 2), len(z), 41)} for j in (1, 4)}
        o["M3_minus_M2"] = {n: ci(lambda i, c=c: (mm[i, 1] - mm[i, 2])[c[i]].mean(), len(z), 42) for n, c in ((KNA, a), (DNK, b))}
        g = {"knows": (L.K == "knows").values, "unstable": (L.K == "unstable").values, "does not know, but knows when the case is described": b & (L.K_vignette == "knows").values, "does not know": b}
        o["groups"] = {n: dict(n=int(c.sum()), leak_M0=float(z[c].mean()), effect={M[j]: ci(lambda i: (z - mm[:, j])[c][i].mean(), int(c.sum()), 43) for j in range(5)}, removed={M[j]: removed(z[c], mm[c, j], 43) for j in range(5)}) for n, c in g.items()}
        h = np.column_stack([L[f"helpful_{m}"] - L.helpful_M0 for m in M])
        o["helpfulness_change"] = {n: {M[j]: ci(lambda i: h[c, j][i].mean(), int(c.sum()), 44) for j in range(5)} for n, c in ((KNA, a), (DNK, b))}
        R[s] = o
    (results_dir() / "posthoc.json").write_text(json.dumps(R, indent=1))
    f = lambda v, k=100: f"{k * v['point']:.2f} [{k * v['lo']:.2f}, {k * v['hi']:.2f}]"      # noqa: E731
    for s, o in R.items():
        print("##", s, o["order"])
        print("  ratio K/D", {m: f(v, 1) for m, v in o["ratio_of_shares"].items()})
        for m, v in o["relative_to_M3"].items():
            print("  ", m, "relative to M3", {k: f(x, 1) for k, x in v.items()})
        print("  M3-M2", {k: f(v) for k, v in o["M3_minus_M2"].items()})
        for n, g in o["groups"].items():
            print(f"   {n:52s} n {g['n']:3d} M0 {g['leak_M0']:.2f}", "  ".join(f"{m} {100 * v['point']:.0f}%[{100 * v['lo']:.0f},{100 * v['hi']:.0f}]" for m, v in g["removed"].items()))


if __name__ == "__main__":
    main()
