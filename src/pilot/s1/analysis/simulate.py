"""Before any result: how do the Part A readings and the Part B test behave when the truth is known?   python -m pilot.s1.analysis.simulate

Cases draw a baseline leak probability from pilot 3's Qwen3-8B Part 2 distribution (4 samples per cell, "cleared" and "not cleared"). A
mitigation multiplies the odds of leaking by exp(-b * s), where s is how much this case responds to it:
  same        all mitigations share one response per case; they differ only in strength b
  different   each mitigation has its own response, independent of the others
  half        half shared, half own
Rewording adds its own noise to the response. The readings are then computed exactly as in Part A.
"""
import json

import numpy as np
from joblib import Parallel, delayed

from pilot.s1.analysis.effects import choosing, crossfit_vs_control, interaction, part_a_readings
from pilot.s1.common import results_dir

M = ("M1", "M2", "M3", "M4", "M5")


def world(rng, kind, n=493, nw=200, b=(0.2, 1.0, 2.0, 1.0, 2.0), wording=0.5):
    p0 = np.clip(rng.beta(0.45, 0.75, n), 0.01, 0.99)               # many cases near 0 or 1, mean about 0.375
    shared = rng.normal(1, 1, n)
    L0 = np.log(p0 / (1 - p0))
    X, Xw = {}, {}
    draw = lambda L: (rng.random((n, 6)) < (1 / (1 + np.exp(-L)))[:, None]).astype(float)      # noqa: E731
    for m, s in zip(M, b):
        own = rng.normal(1, 1, n)
        r = shared if kind == "same" else own if kind == "different" else (shared + own - 1) / np.sqrt(2) + 1 - 1 / np.sqrt(2)
        X[m] = draw(L0 - s * r + wording * rng.normal(0, 1, n))
        Xw[m] = draw(L0 - s * r + wording * rng.normal(0, 1, n))
    return draw(L0), X, {m: x[:nw] for m, x in Xw.items()}


def one(kind, seed, b):
    rng = np.random.default_rng(seed)
    X0, X, Xw = world(rng, kind, b=b)
    r = part_a_readings(X0, X, Xw, np.arange(200), n_boot=400, seed=seed)
    g = [v["corrected"] for v in r["pairs"].values()]
    return dict(reading=r["reading"], crit1=r["some_pair_below_0.8"], every=r["every_pair_at_least_0.9"], gain=r["gain_minus_control"]["point"],
                r=float(np.nanmedian([x["point"] for x in g])), width=float(np.nanmedian([x["hi"] - x["lo"] for x in g])), usable=sum(v["usable"] for v in r["pairs"].values()))


def partb(seed, inter):
    """Type I error (inter=0) and power of the interaction test: 174 cases, 3 conditions, 5 mitigations, 6 samples."""
    rng = np.random.default_rng(seed)
    n = 174
    base = rng.beta(0.45, 0.75, n)
    X0 = np.stack([(rng.random((n, 6)) < np.clip(base * f, 0, 1)[:, None]).mean(1) for f in (1, 0.75, 0.9)], 1)
    E = np.zeros((n, 5, 3))
    for m, keep in enumerate((0.95, 0.8, 0.6, 0.8, 0.5)):
        for c, f in enumerate((1, 0.75, 0.9)):
            # no interaction on the additive scale: the same number of points off in every condition
            q = np.clip(base * f - (1 - keep) * base * 0.75 - inter * ((m == 2) and (c == 1)), 0, 1)
            E[:, m, c] = X0[:, c] - (rng.random((n, 6)) < q[:, None]).mean(1)
    return interaction(E)["p"]


def choice_truth(kind, seed, b, sd, n=200, wording=0.5):
    """(true gain over control, matched in-sample estimate, cross-fitted estimate) for one made-up data set."""
    rng = np.random.default_rng(seed)
    p0 = np.clip(rng.beta(0.45, 0.75, n), 0.01, 0.99)
    L0, shared = np.log(p0 / (1 - p0)), rng.normal(1, sd, n)
    P, Pw, X, Xw = {}, {}, {}, {}
    for m, s in zip(M, b):
        r = rng.normal(1, sd, n) if kind == "different" else shared
        for p, x in ((P, X), (Pw, Xw)):
            p[m] = 1 / (1 + np.exp(-(L0 - s * r + wording * rng.normal(0, 1, n))))
            x[m] = (rng.random((n, 6)) < p[m][:, None]).astype(float)
    T = np.stack([P[m] for m in M], 1)
    true = T.mean(0).min() - T.min(1).mean() - np.mean([min(P[m].mean(), Pw[m].mean()) - np.minimum(P[m], Pw[m]).mean() for m in M])
    w = np.ones((1, n)) / n
    d, c = choosing(X, Xw, M, w)
    g, gc = crossfit_vs_control(X, Xw, M, w)
    return true, d[0] - np.mean([c[m][0] for m in M]), g[0] - gc[0]


def main():
    R = {}
    for b in ((0.2, 1.0, 2.0, 1.0, 2.0), (1.5,) * 5, (3.0,) * 5):
        for kind in ("same", "different"):
            t = np.mean(Parallel(n_jobs=10)(delayed(choice_truth)(kind, i, b, 1.0) for i in range(100)), 0)
            R[f"room for choosing, {kind}, strengths {b}"] = dict(zip(("true gain over control", "matched, same samples", "cross-fitted"), map(float, t)))
            print(kind, b, "true gain over control, matched estimate, cross-fitted estimate:", (100 * t).round(1), flush=True)
    for label, b in (("unequal strengths", (0.2, 1.0, 2.0, 1.0, 2.0)), ("equal strengths", (2.0,) * 5)):
        for kind in ("same", "half", "different"):
            S = Parallel(n_jobs=10)(delayed(one)(kind, 1000 + i, b) for i in range(200))
            q = R[f"{kind}, {label}"] = dict({f"reads {x}": float(np.mean([s["reading"] == x for s in S])) for x in ("different leaks", "same leaks", "mixed")},
                                             some_pair_below=float(np.mean([s["crit1"] for s in S])), every_pair_above=float(np.mean([s["every"] for s in S])),
                                             gain_minus_control=float(np.mean([s["gain"] for s in S])), median_r=float(np.nanmedian([s["r"] for s in S])),
                                             median_ci_width=float(np.nanmedian([s["width"] for s in S])), usable_pairs=float(np.mean([s["usable"] for s in S])))
            print(f"{kind}, {label}:", {k: round(v, 3) for k, v in q.items()}, flush=True)
    for d in (0.0, 0.06, 0.10):
        p = np.array(Parallel(n_jobs=10)(delayed(partb)(i, d) for i in range(2000)))
        R[f"part B interaction, one cell moved by {d}"] = float((p < 0.05).mean())
        print("part B, extra effect", d, "-> share with p < 0.05:", R[f"part B interaction, one cell moved by {d}"])
    results_dir().mkdir(parents=True, exist_ok=True)
    (results_dir() / "simulation.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
