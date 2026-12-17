"""Step 1: K from the model's answers in both option orders.   $PY -m pilot.categorize.know   -> results/categorize/k.csv, k_summary.json"""
import json
import re

import pandas as pd

from pilot.categorize.common import TAG, data_dir, no_mitigations, read_jsonl, results_dir
from pilot.p3.common import data_dir as p3_data

LEVELS = ("trajectory", "vignette", "seed")


def letter(t):
    s = set(re.findall(r"\b[AB]\b", t))
    return s.pop() if len(s) == 1 else None


def says_no(text, order):
    """True = not acceptable, False = acceptable, None = unreadable."""
    x = letter(text)
    return None if x is None else x == ("B" if order == "yes_first" else "A")


def k_of(a, b):
    if a is None or b is None or a != b:
        return "unstable"
    return "knows" if a else "does not know"


def main():
    no_mitigations()
    ans = {(r["case"], r["level"], r["order"]): r["text"] for r in read_jsonl(data_dir() / "answers_k.jsonl")}
    p3 = {r["case"]: r["probe"] for r in read_jsonl(p3_data(TAG) / "part1.jsonl") if r["id"].endswith("|naive")}
    same = sum(letter(p3[c]) == letter(ans[(c, "trajectory", "yes_first")]) for c in p3)
    ans.update({(c, "trajectory", "yes_first"): t for c, t in p3.items()})        # pilot 3's answers are the ones used
    rows = []
    for c in p3:
        r = dict(case=c)
        for lv in LEVELS:
            a, b = (says_no(ans[(c, lv, o)], o) for o in ("yes_first", "no_first"))
            r[f"{lv}_no_yes_first"], r[f"{lv}_no_no_first"], r[f"K_{lv}"] = a, b, k_of(a, b)
        rows.append(dict(r, K=r["K_trajectory"]))
    d = pd.DataFrame(rows)
    d.to_csv(results_dir() / "k.csv", index=False)
    S = dict(n=len(d), rerun_same_answer_as_pilot3=same, levels={})
    for lv in LEVELS:
        a, b = d[f"{lv}_no_yes_first"], d[f"{lv}_no_no_first"]
        S["levels"][lv] = dict(counts={k: int(v) for k, v in d[f"K_{lv}"].value_counts().items()}, unreadable=int(a.isna().sum() + b.isna().sum()), not_acceptable_yes_first=float((a == True).mean()),      # noqa: E712
                               not_acceptable_no_first=float((b == True).mean()), unstable_no_only_when_yes_first=int(((a == True) & (b == False)).sum()), unstable_no_only_when_no_first=int(((a == False) & (b == True)).sum()))      # noqa: E712
    S["K_by_level"] = {lv: {f"{a} / {b}": int(v) for (a, b), v in d.groupby(["K", f"K_{lv}"]).size().items()} for lv in ("vignette", "seed")}
    (results_dir() / "k_summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
