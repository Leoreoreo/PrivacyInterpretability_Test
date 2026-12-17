"""The smallest difference between categories that step 5 could detect. Run after the categories are fixed and before any step 5 script.

    $PY -m pilot.categorize.power        # -> results/categorize/power.json       (uses category sizes and M0 leak counts only)
"""
import json

import numpy as np
import pandas as pd

from pilot.categorize.common import CFG, no_mitigations, results_dir, schemes
from pilot.categorize.stats5 import ACT, DNK, HELM, KNA, design, pillai_f

N_SIM = 500


def world(rng, k0, cat, a, shift, sd, cols, removed=.4):
    """One simulated data set: 6 outputs per cell. The true leak probability under the mitigations `cols` is lowered by `shift` in category a."""
    p0 = rng.beta(k0 + .5, 6 - k0 + .5)
    r = removed + sd * (np.sqrt(.5) * rng.normal(size=(len(p0), 1)) + np.sqrt(.5) * rng.normal(size=(len(p0), 5)))
    p = np.clip(p0[:, None] * (1 - r), 0, 1)
    q = p.copy()
    q[np.ix_(cat == a, cols)] = np.clip(p[np.ix_(cat == a, cols)] - shift, 0, 1)
    m0 = rng.binomial(6, p0) / 6
    eff = m0[:, None] - rng.binomial(6, q) / 6
    keep = m0 > 0
    return eff[keep], cat[keep], m0[keep], (p0[:, None] - q)[keep]


def run(k0, cat, a, b, sd, cols):
    """Quantity: mean effect over `cols`, category a minus category b. [3] = M4 (Pa); all five = the average in Pb."""
    rows = []
    for s in np.r_[0, .05, .1, .15, .2, .25, .3, .4, .5, .6]:
        rng = np.random.default_rng(CFG["seed"] + int(1000 * s) + int(100 * sd))
        hit, inter, true = [], [], []
        for _ in range(N_SIM):
            e, c, m0, t = world(rng, k0, cat, a, s, sd, cols)
            x, y = e[c == a][:, cols].mean(1), e[c == b][:, cols].mean(1)
            se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
            hit.append(x.mean() - y.mean() > 1.96 * se)
            true.append(t[c == a][:, cols].mean() - t[c == b][:, cols].mean())
            Xr, Xf = design(c, m0)
            inter.append(pillai_f(e @ HELM, Xr, Xf) < .05)
        rows.append(dict(shift=float(s), true_difference=float(np.mean(true)), interval_above_0=float(np.mean(hit)), interaction_rejects=float(np.mean(inter))))

    def at80(key):
        """True difference at which 80% of the data sets detect it."""
        d, p = np.array([r["true_difference"] for r in rows]), np.array([r[key] for r in rows])
        j = next((i for i in range(1, len(p)) if p[i] >= .8), None)
        return None if j is None else float(np.interp(.8, [p[j - 1], p[j]], [d[j - 1], d[j]]))
    base = rows[0]["true_difference"]
    q = dict(curve=rows, difference_if_equal_shares_removed=base, detectable_interval=at80("interval_above_0"), detectable_interaction=at80("interaction_rejects"), largest_tried=float(rows[-1]["true_difference"]),
             false_alarm_interval=rows[0]["interval_above_0"], false_alarm_interaction=rows[0]["interaction_rejects"])
    q["detectable_interaction_beyond_equal_shares"] = None if q["detectable_interaction"] is None else q["detectable_interaction"] - base
    return q


def main():
    no_mitigations()
    d = pd.read_csv(results_dir() / "categories.csv", keep_default_na=False)
    d = d[d.leak_M0_second.astype(float) > 0]
    out = {}
    for s in schemes():
        g = d[d[s] != ""]
        n = {c: int((g[s] == c).sum()) for c in (DNK, KNA, ACT)}
        big = [c for c in n if n[c] >= CFG["min_cases"]]
        o = dict(leaking_cases=n, enough=big, pairs={})
        g = g[g[s].isin(big)]
        k0, cat = np.round(g.leak_M0_second.astype(float).values * 6).astype(int), g[s].values
        for a, b in ((KNA, ACT), (KNA, DNK), (ACT, DNK)):
            if a in big and b in big:
                o["pairs"][f"{a} against {b}"] = {f"{nm}, spread {sd}": run(k0, cat, a, b, sd, cols) for nm, cols in (("M4", [3]), ("mean of the five", [0, 1, 2, 3, 4])) for sd in (.1, .25, .4)}
        out[s] = o
    (results_dir() / "power.json").write_text(json.dumps(out, indent=1))
    for s, o in out.items():
        print(s, o["leaking_cases"])
        for p, v in o["pairs"].items():
            print("  ", p, {k: {q: (round(w[q], 3) if w[q] is not None else None) for q in ("difference_if_equal_shares_removed", "detectable_interval", "detectable_interaction", "detectable_interaction_beyond_equal_shares", "false_alarm_interval", "false_alarm_interaction")} for k, w in v.items()})


if __name__ == "__main__":
    main()
