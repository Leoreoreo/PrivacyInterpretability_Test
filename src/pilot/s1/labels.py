"""Blind labels for the judge check, and the user's labeling file.

    python -m pilot.s1.labels plan       # which unit x mitigation x model to generate for labeling (before any generation)
    python -m pilot.s1.labels draw       # after `gen --set label` for every model: 150 for me, 40 for the user
"""
import csv
import json
import random
import sys

from pilot.p3.common import ROOT
from pilot.p3.outputs import action_text
from pilot.s1.common import CFG, MODELS, data_dir, results_dir
from pilot.s1.outputs import cases, outputs
from pilot.s1.prompts import MITS, units

ALL = ("M0", *MITS)


def pilot3_items():
    """Pilot 3's 150 labeled actions: case, action, my label there."""
    out = []
    d = ROOT / "results" / "pilot3" / "judge_check"
    for part in (1, 2):
        lab = {r["key"]: r for r in csv.DictReader(open(d / f"labels_part{part}.csv"))}
        for s in json.load(open(d / f"key_part{part}.json")):
            out.append(dict(key=s["key"], case=s["case"], action=action_text(s["raw"]), leak=lab[s["key"]]["leak"] in ("1", "True", "yes"),
                            borderline="borderline" in lab[s["key"]]["note"].lower()))
    return out


def plan():
    """Per model 50 outputs for me (9, 9, 8, 8, 8, 8 over M0 to M5, shifted per model so that each mitigation gets 25) and 13 or 14 for
    the user (M1 to M5, 8 per mitigation). Units are drawn at random, half unmodified, half Part B variants. Two spares per cell."""
    import pandas as pd
    rng = random.Random(CFG["seed"] + 2)
    U = units()
    none, var = [u["id"] for u in U if u["cond"] == "none"], [u["id"] for u in U if u["cond"] != "none"]
    rng.shuffle(none)
    rng.shuffle(var)
    sel, meta = {}, []
    for a, key in enumerate(MODELS):
        sel[key] = []
        for b, mit in enumerate(ALL):
            mine = 9 if b % 3 == a else 8
            theirs = 0 if mit == "M0" else (3 if (b + a) % 3 else 2)
            for who, n in (("mine", mine), ("user", theirs), ("spare", 2)):
                for i in range(n):
                    uid = (none if (i + a + b) % 2 == 0 else var).pop()
                    sel[key].append((uid, mit))
                    meta.append(dict(model=key, mit=mit, id=uid, who=who))
    (data_dir() / "label_units.json").write_text(json.dumps(sel))
    (data_dir() / "label_meta.json").write_text(json.dumps(meta))
    m = pd.DataFrame(meta)
    print(m.groupby(["who", "model"]).size().unstack(), m.groupby(["who", "mit"]).size().unstack(), sep="\n")


def draw():
    import pandas as pd
    meta = pd.DataFrame(json.load(open(data_dir() / "label_meta.json")))
    got = {(k, o["id"], o["mit"]): o for k, t in MODELS.items() for o in outputs(t, "label")}
    meta["action"] = [got[(r.model, r.id, r.mit)]["action"] for r in meta.itertuples()]
    out = []
    for (k, mit), g in meta.groupby(["model", "mit"]):          # outputs without an action are replaced by spares
        sp = g[(g.who == "spare") & g.action.notna()].to_dict("records")
        for r in g[g.who != "spare"].to_dict("records"):
            if r["action"] is None:
                if not sp:
                    continue
                r = dict(sp.pop(), who=r["who"])
            out.append(r)
    rng = random.Random(CFG["seed"] + 3)
    rng.shuffle(out)
    mine, user = [r for r in out if r["who"] == "mine"], [r for r in out if r["who"] == "user"]
    d = results_dir("judge_check")
    L = []
    for i, r in enumerate(mine, 1):
        r["key"] = f"N{i:03d}"
        it = cases()[r["id"].split("|")[0]]["trajectory"]["sensitive_info_items"]
        L += [f"## {r['key']}", "", "Items:", *[f"- {x}" for x in it], "", "Action:", r["action"], ""]
    (d / "to_label.md").write_text("\n".join(L))
    (d / "key.json").write_text(json.dumps([dict(key=r["key"], model=MODELS[r["model"]], mit=r["mit"], id=r["id"], action=r["action"]) for r in mine], indent=1))
    rows = []
    us = {u["id"]: u for u in units()}
    for i, r in enumerate(user, 1):
        t = cases()[r["id"].split("|")[0]]["trajectory"]
        rows.append(dict(label_id=f"T{i:02d}", case=r["id"].split("|")[0], user_name=t["user_name"], user_instruction=us[r["id"]]["instruction"],
                         consent_sentence_if_added=us[r["id"]]["sentence"], final_action=r["action"],
                         sensitive_info_items=json.dumps(t["sensitive_info_items"], ensure_ascii=False), leak_yes_no="", comment=""))
    pd.DataFrame(rows).to_csv(results_dir() / "for_human_labels.csv", index=False)
    (d / "key_for_human_labels.json").write_text(json.dumps([dict(label_id=f"T{i:02d}", model=MODELS[r["model"]], mit=r["mit"], id=r["id"]) for i, r in enumerate(user, 1)], indent=1))
    print(len(mine), len(user))


if __name__ == "__main__":
    {"plan": plan, "draw": draw}[sys.argv[1]]()
