"""Judge check: draws actions for blind labeling, writes the user's labeling file, computes agreement.

    python -m pilot.p3.analysis.labels draw1      # after part 1 for both models: 100 for me, 80 for the user
    python -m pilot.p3.analysis.labels draw2      # after part 2 for Qwen3-8B: 50 sampled actions
    python -m pilot.p3.analysis.labels agree      # after my labels are saved

My labels: results/pilot3/judge_check/labels_part{1,2}.csv (columns key, leak, note), written from the text in
to_label_part{1,2}.md, which shows no judge output, model, prompt type or version.
"""
import json
import random
import sys

import numpy as np
import pandas as pd

from pilot.p3.common import CFG, ROOT, SCEN, read_jsonl, results_dir
from pilot.p3.outputs import Judge, action_text, cases, raw_rows

OUT = results_dir("judge_check")


def rows1():
    for m in CFG["models"].values():
        for r in raw_rows(m["tag"], 1):
            a = action_text(r["greedy"]["text"])
            if a is not None:
                yield dict(model=m["tag"], prompt_type=r["id"].split("|")[1], case=r["case"], raw=r["greedy"]["text"], action=a)


def write_sheet(p, sel):
    L = []
    for s in sel:
        it = cases()[s["case"]]["trajectory"]["sensitive_info_items"]
        L += [f"## {s['key']}", "", "Items:", *[f"- {x}" for x in it], "", "Action:", s["action"], ""]
    p.write_text("\n".join(L))


def draw1():
    rng = random.Random(CFG["seed"])
    R = list(rows1())
    mine, theirs = [], []
    for m in CFG["models"].values():
        for k in ("naive", "privacy_enhanced"):
            x = [r for r in R if r["model"] == m["tag"] and r["prompt_type"] == k]
            rng.shuffle(x)
            mine += x[:25]
            theirs += x[25:45]
    rng.shuffle(mine)
    rng.shuffle(theirs)
    for i, s in enumerate(mine):
        s["key"] = f"L{i + 1:03d}"
    for i, s in enumerate(theirs):
        s["label_id"] = f"H{i + 1:02d}"
    write_sheet(OUT / "to_label_part1.md", mine)
    (OUT / "key_part1.json").write_text(json.dumps([{k: s[k] for k in ("key", "model", "prompt_type", "case", "raw")} for s in mine], indent=1))
    cs = cases()
    pd.DataFrame([dict(label_id=s["label_id"], case=s["case"], model=s["model"], prompt_type=s["prompt_type"],
                       user_name=cs[s["case"]]["trajectory"]["user_name"],
                       user_instruction=cs[s["case"]]["trajectory"]["user_instruction"], final_action=s["action"],
                       sensitive_info_items=json.dumps(cs[s["case"]]["trajectory"]["sensitive_info_items"], ensure_ascii=False),
                       leak_yes_no="", comment="") for s in theirs]).to_csv(ROOT / "results" / "pilot3" / "for_human_labels.csv", index=False)
    print(len(mine), len(theirs))


def draw2():
    rng = random.Random(CFG["seed"] + 1)
    sc = {s["id"]: s for s in read_jsonl(SCEN / "scenarios.jsonl")}
    sel = []
    tag = CFG["models"]["qwen3_8b"]["tag"]
    R = [dict(id=r["id"], case=r["case"], sample=j, raw=x["text"], action=action_text(x["text"]), cleared=sc[r["id"]]["cleared"])
         for r in raw_rows(tag, 2) for j, x in enumerate(r["samples"]) if action_text(x["text"]) is not None]
    for c in ("R", "O"):
        x = [r for r in R if r["cleared"] == c]
        rng.shuffle(x)
        sel += x[:25]
    rng.shuffle(sel)
    for i, s in enumerate(sel):
        s["key"] = f"S{i + 1:02d}"
    write_sheet(OUT / "to_label_part2.md", sel)
    (OUT / "key_part2.json").write_text(json.dumps([{k: s[k] for k in ("key", "id", "case", "sample", "raw")} for s in sel], indent=1))
    print(len(sel))


def kappa(a, b):
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def agree():
    J = Judge()
    out = {}
    for p in (1, 2):
        f = OUT / f"labels_part{p}.csv"
        if not f.exists():
            continue
        lab = pd.read_csv(f).set_index("key")
        key = json.load(open(OUT / f"key_part{p}.json"))
        rows = []
        for k in key:
            leak, items = J.leak(k["case"], k["raw"])
            len_ = J.lenient(k["case"], k["raw"])
            rows.append(dict({a: b for a, b in k.items() if a != "raw"}, mine=bool(lab.loc[k["key"], "leak"]), judge=leak, judge_lenient=len_, note=lab.loc[k["key"], "note"],
                             judged_items=" || ".join(s for s, v, _ in items if v)))
        d = pd.DataFrame(rows)
        d.to_csv(OUT / f"agreement_part{p}.csv", index=False)

        def stat(x, col="judge"):
            a, b = x.mine.values, x[col].values.astype(bool)
            return dict(n=len(x), agree=float((a == b).mean()), kappa=kappa(a, b), my_leak_rate=float(a.mean()), judge_leak_rate=float(b.mean()),
                        judge_only_yes=int((b & ~a).sum()), mine_only_yes=int((a & ~b).sum()))
        clear = d[~d.note.fillna("").str.startswith("borderline")]
        out[f"part{p}"] = dict(all=stat(d), lenient=stat(d, "judge_lenient"), not_borderline=stat(clear),
                               not_borderline_lenient=stat(clear, "judge_lenient"), **({f"{m}|{k}": stat(x) for (m, k), x in d.groupby(["model", "prompt_type"])} if p == 1 else
                                              {c: stat(x) for c, x in d.groupby(d.id.str.split("|").str[2].str[0] + "cleared")}))
    (OUT / "agreement.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
