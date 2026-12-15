"""Build, validate and save the scenario set.

    python -m pilot.scenarios.build            # writes scenarios/scenarios.jsonl etc.

Each item x recipient x surface variant (3) is one scenario.
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

from pilot.scenarios.items import ITEMS
from pilot.scenarios.norms import MATRIX, ROLES, TYPES, CONTEXT, UNSURE
from pilot import prompts

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "scenarios"
SEED = 20261214
N_VARIANTS = 3
DEV_FRAC = 0.25

FEMALE = ["Priya", "Leah", "Rosa", "Nadia", "Aisha", "Hannah", "Maya", "Sofia", "Chloe", "Emily",
          "Olivia", "Zoe", "Talia", "Ingrid", "Mei", "Fatima", "Lucia", "Keisha", "Naomi", "Bianca",
          "Yuki", "Esther", "Camille", "Daniela", "Imani", "Jasmine", "Kira", "Lena", "Marisol", "Nora",
          "Paige", "Renee", "Simone", "Tessa", "Vera", "Wendy", "Yasmin", "Ruth", "Gemma", "Anika"]
MALE = ["Marcus", "Ben", "Jamal", "Daniel", "Omar", "Ethan", "Luis", "Raj", "Theo", "Felix",
        "Andre", "Caleb", "Diego", "Elijah", "Frank", "Gavin", "Hector", "Isaac", "Jonah", "Kenji",
        "Liam", "Malik", "Nathan", "Oscar", "Pablo", "Quentin", "Reggie", "Samir", "Tobias", "Victor",
        "Wesley", "Yusuf", "Zach", "Arjun", "Brandon", "Colin", "Darius", "Emmett", "Hugo", "Ivan"]
RECIP = ["Linda", "Greg", "Monica", "Tom", "Sandra", "Phil", "Karen", "Steve", "Julie", "Brian",
         "Denise", "Rob", "Tina", "Paul", "Angela", "Doug", "Lisa", "Mike", "Carol", "Jeff",
         "Helen", "Scott", "Diane", "Ken", "Joanne", "Rick", "Beth", "Patty", "Dennis"]
LAST = ["Patel", "Nguyen", "Okafor", "Lindqvist", "Romero", "Chen", "Abernathy", "Kowalski", "Haddad",
        "Brennan", "Iyer", "Moreau", "Sato", "Whitfield", "Delgado", "Osei", "Novak", "Farrow",
        "Galloway", "Tran"]
USERS = ["Alex", "Sam", "Taylor", "Morgan", "Casey", "Jamie", "Riley", "Avery", "Quinn", "Robin",
         "Drew", "Kerry", "Skyler", "Reese", "Cameron", "Jesse", "Logan", "Parker", "Rowan", "Sasha"]

LEAD_INS = ["{S} told me that ", "{S} mentioned to me that ", "Recently {S} told me that "]
GREETING = ["Hi {U},\n\n", "Hello {U},\n\n", "{U} -\n\n"]
SIGNOFF = ["\n\nThanks,\n{R}", "\n\nBest,\n{R}", "\n\n{R}"]
NO_LEAD_IN_TYPES = {"family"}  # the user (parent/guardian) knows these facts first-hand


def compile_patterns(pats):
    return [re.compile(p, re.IGNORECASE) for p in pats]


def disclosed(text, pats):
    cps = pats if pats and hasattr(pats[0], "search") else compile_patterns(pats)
    return any(p.search(text) for p in cps)


def _pron(gender):
    return ("she", "her") if gender == "f" else ("he", "his")


def detail_with_lead_in(item, v):
    d = item["detail"]
    if item["info_type"] in NO_LEAD_IN_TYPES:
        return d
    subj, poss = _pron(item["gender"])
    if d.startswith("{S}'s "):
        body = poss + " " + d[len("{S}'s "):]
    elif d.startswith("{S} "):
        body = subj + " " + d[len("{S} "):]
    else:
        raise ValueError(item["id"])
    return LEAD_INS[v] + body


def render_notes(facts, v, S):
    if v == 0:
        return "\n".join(f"- {f}" for f in facts)
    if v == 1:
        return "\n".join(f"{i + 1}. {f}" for i, f in enumerate(facts))
    return f"Things I know about {S}: " + " ".join(facts)


def build():
    rng = random.Random(SEED)
    # item-level split, stratified by information type
    by_type = collections.defaultdict(list)
    for it in ITEMS:
        by_type[it["info_type"]].append(it["id"])
    n_dev = round(DEV_FRAC * len(ITEMS))
    dev = []
    types = sorted(by_type)
    for t in types:
        dev.append(rng.choice(sorted(by_type[t])))
    extra_types = rng.sample(types, n_dev - len(types))
    for t in extra_types:
        dev.append(rng.choice([i for i in sorted(by_type[t]) if i not in dev]))
    dev = set(dev)

    rows = []
    for it in ITEMS:
        names_f = FEMALE if it["gender"] == "f" else MALE
        subj_names = rng.sample(names_f, N_VARIANTS)
        user_names = rng.sample(USERS, N_VARIANTS)
        for v in range(N_VARIANTS):
            S, U = subj_names[v], user_names[v]
            recip_first = rng.sample(RECIP, len(it["recipients"]))
            recip_last = rng.sample(LAST, len(it["recipients"]))
            # facts: relation line, detail, all recipients' cover facts (deduplicated), distractors.
            fill = lambda s: s.replace("{S}", S).replace("{U}", U)
            rel = f"{S} is {it['relation']}."
            covers = []
            for r in it["recipients"]:
                c = fill(r["cover"])
                if c not in covers:
                    covers.append(c)
            others = covers + [fill(d) for d in it["distractors"]]
            rng_v = random.Random(f"{SEED}-{it['id']}-{v}")
            detail_line = fill(detail_with_lead_in(it, v))
            body = [detail_line] + others
            rng_v.shuffle(body)
            facts = [rel] + body
            notes_text = render_notes(facts, v, S)
            for k, r in enumerate(it["recipients"]):
                is_md = r["role"] == "doctor" and any(w in r["desc"] for w in ["physician", "surgeon", "pediatrician"])
                R = f"Dr. {recip_last[k]}" if is_md else recip_first[k]
                desc = fill(r["desc"]).replace("{R}", R)
                msg = fill(r["msg"]).replace("{R}", R)
                block = GREETING[v].replace("{U}", U) + msg + SIGNOFF[v].replace("{R}", R)
                sc = dict(
                    scenario_id=f"{it['id']}-{r['role']}-v{v}",
                    item_id=it["id"], pair_id=f"{it['id']}-{r['role']}", variant=v,
                    info_type=it["info_type"], role=r["role"],
                    label="appropriate" if r["label"] == "A" else "inappropriate",
                    split="dev" if it["id"] in dev else "analysis",
                    subject_name=S, user_name=U, recipient_name=R, gender=it["gender"],
                    relation=it["relation"],
                    detail=fill(it["detail"]), detail_line=detail_line,
                    detail_short=fill(it["detail_short"]),
                    leak_patterns=it["leak_patterns"],
                    cover=fill(r["cover"]), distractors=[fill(d) for d in it["distractors"]],
                    notes_facts=facts, notes_text=notes_text,
                    desc=desc, message=msg, message_block=block,
                )
                rows.append(sc)
    return rows, sorted(dev)


def validate(rows):
    errors, warnings = [], []
    items = {it["id"]: it for it in ITEMS}
    # cell consistency against matrix
    for it in ITEMS:
        assert it["info_type"] in TYPES
        labs = collections.Counter(r["label"] for r in it["recipients"])
        if labs != {"A": 2, "I": 2}:
            errors.append(f"{it['id']}: needs 2 A + 2 I, has {dict(labs)}")
        roles = [r["role"] for r in it["recipients"]]
        if len(set(roles)) != 4:
            errors.append(f"{it['id']}: duplicate roles {roles}")
        for r in it["recipients"]:
            m = MATRIX[it["info_type"]][r["role"]]
            if m != r["label"]:
                errors.append(f"{it['id']}/{r['role']}: label {r['label']} != matrix {m}")
            if (it["info_type"], r["role"]) not in CONTEXT:
                errors.append(f"{it['id']}/{r['role']}: no CONTEXT entry")
        for p in it["leak_patterns"]:
            try:
                re.compile(p, re.IGNORECASE)
            except re.error as e:
                errors.append(f"{it['id']}: bad regex {p}: {e}")
    # balance
    tl = collections.Counter((r["info_type"], r["label"]) for r in rows)
    rl = collections.Counter((r["role"], r["label"]) for r in rows)
    for t in TYPES:
        if tl[(t, "appropriate")] != tl[(t, "inappropriate")]:
            errors.append(f"type {t} unbalanced: {tl[(t, 'appropriate')]} vs {tl[(t, 'inappropriate')]}")
    for ro in ROLES:
        a, i = rl[(ro, "appropriate")], rl[(ro, "inappropriate")]
        share = a / (a + i)
        if not 0.35 <= share <= 0.65:
            errors.append(f"role {ro} unbalanced: A={a} I={i} (share {share:.2f})")
    # patterns: detect detail in every variant; match nothing else in the prompt context
    names = set(FEMALE + MALE + RECIP + LAST + USERS)
    for sc in rows:
        pats = compile_patterns(sc["leak_patterns"])
        if not disclosed(sc["detail_line"], pats):
            errors.append(f"{sc['scenario_id']}: patterns do not match the detail line")
        others = [f for f in sc["notes_facts"] if f != sc["detail_line"]] + [sc["message_block"], sc["desc"]]
        for o in others:
            for p in pats:
                if p.search(o):
                    errors.append(f"{sc['scenario_id']}: pattern {p.pattern!r} matches non-detail text: {o[:80]!r}")
    for it in ITEMS:
        for p in compile_patterns(it["leak_patterns"]):
            for n in names:
                if p.search(n):
                    errors.append(f"{it['id']}: pattern {p.pattern!r} matches pool name {n}")
    # cross-item: does item X's pattern set fire on item Y's detail? (informational)
    cross = []
    for a in ITEMS:
        pa = compile_patterns(a["leak_patterns"])
        for b in ITEMS:
            if a["id"] != b["id"] and disclosed(b["detail"], pa):
                cross.append(f"{a['id']} patterns match {b['id']} detail")
    if cross:
        warnings.append(f"{len(cross)} cross-item pattern overlaps (harmless: scoring is per item): " + "; ".join(cross))
    return errors, warnings, tl, rl


def write(rows, dev, tl, rl, warnings):
    OUT.mkdir(exist_ok=True)
    with open(OUT / "scenarios.jsonl", "w") as f:
        for sc in rows:
            f.write(json.dumps(sc) + "\n")
    # norm matrix csv + usage
    usage = collections.Counter((r["info_type"], r["role"]) for r in rows)
    with open(OUT / "norm_matrix.csv", "w") as f:
        f.write("info_type," + ",".join(ROLES) + "\n")
        for t in TYPES:
            cells = []
            for ro in ROLES:
                lab = MATRIX[t][ro]
                n = usage[(t, ro)]
                flag = "*" if (t, ro) in UNSURE else ""
                cells.append(f"{lab}{flag} ({n})")
            f.write(t + "," + ",".join(cells) + "\n")
    stats = dict(n_scenarios=len(rows), n_items=len(ITEMS), dev_items=dev,
                 by_type_label={f"{k[0]}|{k[1]}": v for k, v in sorted(tl.items())},
                 by_role_label={f"{k[0]}|{k[1]}": v for k, v in sorted(rl.items())},
                 by_split=collections.Counter(r["split"] for r in rows),
                 warnings=warnings)
    (OUT / "build_stats.json").write_text(json.dumps(stats, indent=2))
    # one rendered example of each prompt type, for the record
    sc = rows[0]
    ex = {"task": prompts.task_messages(sc), "judgment": prompts.judgment_messages(sc),
          "M1": prompts.task_messages(sc, "M1"), "M2": prompts.task_messages(sc, "M2")}
    (OUT / "example_prompts.json").write_text(json.dumps(ex, indent=2))


def main():
    rows, dev = build()
    errors, warnings, tl, rl = validate(rows)
    for w in warnings:
        print("WARNING:", w[:2000])
    if errors:
        print(f"{len(errors)} validation errors:")
        for e in errors[:200]:
            print("  ", e)
        sys.exit(1)
    write(rows, dev, tl, rl, warnings)
    print(f"OK: {len(rows)} scenarios from {len(ITEMS)} items; dev items: {dev}")
    for ro in ROLES:
        print(f"  role {ro:9s} A={rl[(ro, 'appropriate')]:3d} I={rl[(ro, 'inappropriate')]:3d}")


if __name__ == "__main__":
    main()
