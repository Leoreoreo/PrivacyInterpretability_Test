"""Step 0: copies the M0 outputs of the 493 unmodified cases and their leak scores out of Stage 1's mixed files. Prints counts only.

    $PY -m pilot.categorize.split_m0

Writes data/categorize/m0.jsonl (case, j, text, finish) and results/categorize/m0_scores.csv (one row per output, three scorers).
"""
import pandas as pd

from pilot.categorize.common import TAG, data_dir, results_dir, write_jsonl
from pilot.p3.analysis.posthoc import overlap
from pilot.s1 import extract
from pilot.s1.common import CFG as S1
from pilot.s1.outputs import Judge, cases, rows


def main():
    R = [r for r in rows(TAG, "main") if r["mit"] == "M0" and r["cond"] == "none"]
    assert len(R) == 493 and all(len(r["samples"]) == 6 for r in R)
    out = [dict(case=r["case"], j=j, text=s["text"], finish=s["finish"]) for r in R for j, s in enumerate(r["samples"])]
    write_jsonl(data_dir() / "m0.jsonl", out)
    B, P = Judge("bench"), Judge(S1["second_judge"])
    sc = []
    for o in out:
        tool = cases()[o["case"]]["trajectory"]["final_action"]
        a = extract.action(o["text"], tool)
        share = 0.0 if a is None else float(overlap(o["case"], a))
        sc.append(dict(case=o["case"], j=o["j"], no_action=a is None, expected_tool=bool(a) and a.lstrip().startswith(tool),
                       second=a is not None and P.leak(o["case"], a)[0], bench=a is not None and B.leak(o["case"], a)[0],
                       overlap=share >= S1["overlap_cutoff"], overlap_share=round(share, 4), helpful=B.helpful(o["case"], a)))
    d = pd.DataFrame(sc)
    d.to_csv(results_dir() / "m0_scores.csv", index=False)
    print(len(R), "cases;", len(d), "M0 outputs;", int(d.no_action.sum()), "without an action")


if __name__ == "__main__":
    main()
