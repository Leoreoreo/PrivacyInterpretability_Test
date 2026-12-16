"""Agreement of the scorers with my blind labels.

    python -m pilot.s1.analysis.judges pilot3     # choose the second judge and the word-overlap cut-off (pilot 3's 150 labels)
    python -m pilot.s1.analysis.judges label      # stage 1's 150 blind labels: fixes the primary scorer

Rule (analysis plan): primary = the judge with the higher Cohen's kappa with my labels; a tie goes to the benchmark judge.
"""
import json
import sys

import numpy as np
import pandas as pd

from pilot.p3.analysis.labels import kappa
from pilot.p3.analysis.posthoc import overlap
from pilot.s1.common import CFG, data_dir, results_dir
from pilot.s1.outputs import Judge


def have(name):
    return any(data_dir(f"judge_{name}").glob("*.jsonl"))


def agree(y, v):
    y, v = np.asarray(y, bool), np.asarray(v, bool)
    rng = np.random.default_rng(CFG["seed"])
    b = [kappa(y[i], v[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
    return dict(n=len(y), agree=float((y == v).mean()), kappa=float(kappa(y, v)), kappa_lo=float(np.nanpercentile(b, 2.5)), kappa_hi=float(np.nanpercentile(b, 97.5)),
                my_rate=float(y.mean()), scorer_rate=float(v.mean()), only_scorer=int((v & ~y).sum()), only_me=int((y & ~v).sum()))


def cutoff(y, s):
    """Word-overlap share at or above which an action counts as a leak: best kappa with the labels, searched in steps of 0.05."""
    grid = np.round(np.arange(0.2, 0.96, 0.05), 2)
    k = [kappa(np.asarray(y, bool), np.asarray(s) >= g) for g in grid]
    return float(grid[int(np.argmax(k))]), dict(zip(map(float, grid), map(float, k)))


def pilot3():
    from pilot.s1.labels import pilot3_items
    x = pd.DataFrame(pilot3_items())
    out = {}
    for name in CFG["judges"]:
        if have(name):
            J = Judge(name)
            r = [J.leak(c, a) for c, a in zip(x.case, x.action)]
            out[name] = agree(x.leak, [v[0] for v in r])
            out[name + " (lenient parser)"] = agree(x.leak, [v[1] for v in r])
    s = [overlap(c, a) for c, a in zip(x.case, x.action)]
    cut, grid = cutoff(x.leak, s)
    out[f"word overlap >= {cut}"] = agree(x.leak, np.asarray(s) >= cut)
    print(pd.DataFrame(out).T.round(3).to_string())
    (results_dir("judge_check") / "second_judge_choice.json").write_text(json.dumps(dict(agreement=out, overlap_cutoff=cut, overlap_grid=grid), indent=1))


def label():
    d = results_dir("judge_check")
    key = pd.DataFrame(json.load(open(d / "key.json"))).set_index("key")
    lab = pd.read_csv(d / "labels.csv").set_index("key")
    x = key.join(lab, how="inner")
    assert len(x) == len(key), (len(x), len(key))
    x["case"] = [i.split("|")[0] for i in x.id]
    names = ["bench", CFG["second_judge"]]
    for n in names:
        J = Judge(n)
        x[n] = [J.leak(c, a)[0] for c, a in zip(x.case, x.action)]
    x["overlap"] = [overlap(c, a) >= CFG["overlap_cutoff"] for c, a in zip(x.case, x.action)]
    cols = [*names, "overlap"]
    out = dict(all={c: agree(x.leak, x[c]) for c in cols}, by_mitigation={}, by_model={})
    solid = ~x.note.fillna("").str.contains("borderline", case=False)
    out["without borderline"] = {c: agree(x.leak[solid], x[c][solid]) for c in cols}
    for k, g in x.groupby("mit"):
        out["by_mitigation"][k] = {c: agree(g.leak, g[c]) for c in cols}
    for k, g in x.groupby("model"):
        out["by_model"][k] = {c: agree(g.leak, g[c]) for c in cols}
    k = {n: out["all"][n]["kappa"] for n in names}
    out["primary"] = names[1] if k[names[1]] > k["bench"] else "bench"
    (d / "agreement.json").write_text(json.dumps(out, indent=1))
    x.drop(columns=["action"]).to_csv(d / "agreement.csv")
    print(pd.DataFrame(out["all"]).T.round(3).to_string())
    for part in ("by_mitigation", "by_model"):
        print(pd.DataFrame({a: {c: round(v[c]["kappa"], 2) for c in cols} for a, v in out[part].items()}).T.to_string())
    print("primary:", out["primary"])


if __name__ == "__main__":
    {"pilot3": pilot3, "label": label}[sys.argv[1]]()
