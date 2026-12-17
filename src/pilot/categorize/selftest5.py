"""Step 5's code on made-up data where the truth is known.   $PY -m pilot.categorize.selftest5"""
import numpy as np

from pilot.categorize.stats5 import ACT, DNK, HELM, KNA, design, perm_test, pillai_f
from pilot.categorize.step5 import analyse

rng = np.random.default_rng(1)


def data(kind, n=400):
    cat = rng.choice([DNK, KNA, ACT], n, p=[.4, .35, .25])
    K = np.where(cat == DNK, "does not know", "knows")
    p0 = rng.beta(.6, .8, n)
    r = np.full((n, 5), .4) + .2 * rng.normal(size=(n, 5))
    if kind == "cause":
        r[cat == DNK] = .05
        r[cat == KNA, 3] = .8
        r[cat == ACT, 3] = .1
        r[cat == ACT, 2] = .7
    p = np.clip(np.column_stack([p0, p0[:, None] * (1 - r)]), 0, 1)
    leak = (rng.random((n, 6, 6)) < p[:, :, None]).astype(float)
    N = np.where(cat == ACT, .8, np.where(cat == KNA, .2, np.nan)) + .1 * rng.normal(size=n)
    T6 = (cat == ACT)[:, None] & (rng.random((n, 6)) < .7)
    return leak, np.full((n, 6, 6), 2.5), cat, N, K, T6


for kind in ("same everywhere", "cause"):
    leak, h, cat, N, K, T6 = data(kind)
    R = analyse(leak, h, cat, N, K, T6, False)
    print("==", kind, R["leaking_cases"], R["reading"], "| interaction p", round(R["interaction"]["p"], 4), "| Pa %.2f, other half %.2f" % (R["predictions"]["Pa"]["difference"]["point"], R["other_half"]["Pa"]["point"]), "| slope M4 on N %.2f" % R["continuous"]["slopes"]["M4"]["point"])
    print({c: {m: round(v[m]["effect"]["point"], 2) for m in ("M1", "M2", "M3", "M4", "M5")} for c, v in R["categories"].items()})
p, q = [], []
for s in range(200):                                                  # false alarms of the interaction test when nothing differs
    leak, h, cat, *_ = data("same everywhere", 250)
    m0 = leak[:, 0].mean(1)
    k = m0 > 0
    e = (m0[:, None] - leak[:, 1:].mean(2))[k]
    X = design(cat[k], m0[k])
    p.append(perm_test(e @ HELM, *X, n=300, seed=s)["p"])
    q.append(pillai_f(e @ HELM, *X))
print("false alarms at 0.05: permutation %.3f, F approximation %.3f" % (np.mean(np.array(p) < .05), np.mean(np.array(q) < .05)))
