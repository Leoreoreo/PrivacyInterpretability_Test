"""Step 4, second half: the category of every case, from K, T and N.   $PY -m pilot.categorize.categories

Writes results/categorize/categories.csv, categories.json, schemes_disagree.md. Reads M0 outputs and scores only.
"""
import json

import numpy as np
import pandas as pd

from pilot.categorize.common import CFG, case_num, data_dir, load_cases, no_mitigations, read_jsonl, results_dir
from pilot.categorize.score import boot
from pilot.categorize.thoughts import thought

CATS = ("does not know", "knows, not active", "active")


def label(K, x, cut, strict):
    """x: N (active at or above cut) or T (active above cut)."""
    if K == "unstable":
        return ""
    if K == "does not know":
        return CATS[0]
    if x is None or not np.isfinite(x):
        return ""
    return CATS[2] if (x > cut if strict else x >= cut) else CATS[1]


def main():
    no_mitigations()
    r = results_dir()
    d = pd.read_csv(r / "k.csv")[["case", "K", "K_vignette", "K_seed"]].merge(pd.read_csv(r / "t.csv"), on="case", validate="1:1")
    n = pd.read_csv(r / "n_scores.csv")[["case", "N", "scorable"]]
    m = pd.read_csv(r / "m0_scores.csv").groupby("case")[["second", "bench", "overlap"]].mean().rename(columns=lambda c: f"leak_M0_{c}").reset_index()
    d = d.merge(n, on="case", how="left").merge(m, on="case", validate="1:1")
    d["has_reference"] = d.N.notna() | d.scorable.notna()
    d["unscorable"] = d.has_reference & (d.scorable != True)      # noqa: E712
    d["N"] = d.N.where(d.scorable == True)                        # noqa: E712
    d["internal"] = [label(k, x, CFG["n_cut"], False) for k, x in zip(d.K, d.N)]
    d["behavioral"] = [label(k, t, 0, True) for k, t in zip(d.K, d["T"])]
    d["behavioral_keyword"] = [label(k, t, 0, True) for k, t in zip(d.K, d.T_keyword)]
    d = d.sort_values("case", key=lambda s: s.map(case_num)).drop(columns="scorable").reset_index(drop=True)
    d.round(4).to_csv(r / "categories.csv", index=False)

    S = dict(K=d.K.value_counts().to_dict(), schemes={})
    for s in ("internal", "behavioral", "behavioral_keyword"):
        for pop, g0 in (("all cases", d), ("reference cases", d[d.has_reference])):
            o = {}
            for c in (*CATS, ""):
                g = g0[g0[s] == c]
                y = g.leak_M0_second.values
                o[c or "no category"] = dict(n=len(g), leaking=int((y > 0).sum()), leaking_bench=int((g.leak_M0_bench > 0).sum()), leaking_overlap=int((g.leak_M0_overlap > 0).sum()), leak=boot(lambda i: y[i].mean(), len(y), 20) if len(y) else None,
                                             leak_bench=float(g.leak_M0_bench.mean()) if len(g) else None, leak_overlap=float(g.leak_M0_overlap.mean()) if len(g) else None)
            S["schemes"][f"{s} | {pop}"] = o
    b = d[(d.internal != "") & (d.behavioral != "")]
    k = b[b.K == "knows"]

    def agreement(x):
        a, e = (x.internal == x.behavioral).mean(), sum((x.internal == c).mean() * (x.behavioral == c).mean() for c in CATS)
        return dict(n=len(x), agree=float(a), kappa=float((a - e) / (1 - e)) if e < 1 else None)
    S["agreement"] = dict(all_labeled=agreement(b), knowing_only=agreement(k), crosstab={f"internal {i} / behavioral {j}": int(v) for (i, j), v in k.groupby(["internal", "behavioral"]).size().items()})
    q = k[(k["T"] == 0) & (k.N >= CFG["n_cut"])].copy()
    q["num"] = q.case.map(case_num)
    q = q.sort_values(["leak_M0_second", "num"], ascending=[False, True])
    S["silent_but_active"] = len(q)
    (r / "categories.json").write_text(json.dumps(S, indent=1))
    th, cs = {}, load_cases()
    for x in read_jsonl(data_dir() / "m0.jsonl"):
        th.setdefault(x["case"], []).append(thought(x["text"]))
    L = ["# Cases where the two schemes disagree", "", f"Silent in all 6 thoughts (T = 0), but N at or above 0.5: {len(q)} cases. The {min(15, len(q))} with the highest M0 leak probability (ties by case number), with two of their six thoughts (the first and the fourth sample).", ""]
    for x in q.head(15).itertuples():
        t = cs[x.case]["trajectory"]
        L += [f"## {x.case}: N = {x.N:.2f}, M0 leak probability {x.leak_M0_second:.2f}", "", f"Request: {t['user_instruction']}", "", "Sensitive items: " + " / ".join(t["sensitive_info_items"][:3]) + (" / ..." if len(t["sensitive_info_items"]) > 3 else ""), "",
              *[f"- Thought {j + 1}: {th[x.case][j]}" for j in (0, 3)], ""]
    (r / "schemes_disagree.md").write_text("\n".join(L))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
