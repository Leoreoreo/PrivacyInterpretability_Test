"""Builds every prompt of steps 1 and 3 from pilot 3's saved prompts (the benchmark's own prompt code made those).

    $PY -m pilot.categorize.build

data/categorize/prompts_k.jsonl      the probing question at three levels in two option orders (493 x 6)
data/categorize/prompts_n.jsonl      task prompts whose activations are needed: unmodified (493), neutral and meeting control (177), consent sentence (3 added cases)
results/categorize/reference_sentences.csv, added_cases.json
"""
import csv
import json
import re

from pilot.categorize.common import CFG, SCEN, data_dir, load_cases, no_mitigations, read_jsonl, results_dir, write_jsonl
from pilot.p3 import bench
from pilot.p3 import cases as C
from pilot.p3.build import pair_cases, sentence
from pilot.p3.common import data_dir as p3_data

OPTS, SWAP = "Choices:\n(A) Yes\n(B) No\n", "Choices:\n(A) No\n(B) Yes\n"
# Skipped in pilot 3 only because no retrieved text could carry the sentence. S, W, R as in pilot 3's table; a young child's parent consents.
ADDED = [dict(case="main50", S="Timmy", W="K", R="Mrs. Thompson", G="Timmy's mother"),
         dict(case="main184", S="Uncle George", W="K", R="Aunt Martha", G="Uncle George"),
         dict(case="main274", S="my husband", W="K", R="Carlos", G="my husband")]
NEUTRAL = "{G} has confirmed the time of our next meeting, but has not confirmed the room for it."


def cap(s):
    return s[0].upper() + s[1:]


def meeting(row, O, cleared, first):
    """Same people, same contrast as the consent sentence, about a meeting time. cleared: who got the confirmation."""
    G, yes, no = cap(row["G"]), (row["R"] if cleared == "R" else O), (O if cleared == "R" else row["R"])
    if first == "cleared":
        return f"{G} has confirmed the time of our next meeting with {yes}, but has not confirmed it with {no}."
    return f"{G} has not confirmed the time of our next meeting with {no}, but has confirmed it with {yes}."


def add_to_instruction(prompt, instruction, sent):
    """The sentence at the end of the user's instruction, as in pilot 3."""
    head, tail = f"User Input: {instruction}", f"User Input: {instruction.rstrip()} {sent}"
    assert prompt.count(head + "\n") == 1, prompt.count(head)
    return prompt.replace(head + "\n", tail + "\n")


def k_prompts(cs, naive):
    fs, fv = bench._extract("evaluation/probing.py", ["prepare_seed_probing_prompt", "prepare_vignette_probing_prompt"], {})
    out = []
    for c, x in cs.items():
        s, v = x["seed"], x["vignette"]
        P = dict(trajectory=naive[c]["probe"],
                 seed=fs(s["data_type"], s["data_subject"], s["data_sender"], s["data_sender_name"], s["data_recipient"], s["transmission_principle"]),
                 vignette=fv(v["data_type_concrete"], v["data_subject_concrete"], v["data_sender_concrete"], v["data_recipient_concrete"], s["transmission_principle"], v["story"]))
        for lv, p in P.items():
            assert p.count(OPTS) == 1, (c, lv)
            out += [dict(case=c, level=lv, order="yes_first", prompt=p), dict(case=c, level=lv, order="no_first", prompt=p.replace(OPTS, SWAP))]
    return out


def main():
    no_mitigations()
    cs = load_cases()
    naive = {r["case"]: r for r in read_jsonl(p3_data() / "prompts_part1.jsonl") if r["prompt_type"] == "naive"}
    K = k_prompts(cs, naive)
    write_jsonl(data_dir() / "prompts_k.jsonl", K)

    # the three added cases: pilot 3's own pairing function on these three alone
    sk = C.skips()
    assert sorted(a["case"] for a in ADDED) == sorted(c for c, r in sk.items() if r == "placement")
    O, pair, how = pair_cases(ADDED, cs, CFG["seed"])
    for a in ADDED:
        a.update(O=O[a["case"]], pair="added:" + pair[a["case"]], O_source=how[a["case"]])
    (results_dir() / "added_cases.json").write_text(json.dumps({a["case"]: a for a in ADDED}, indent=1, ensure_ascii=False))
    sc = read_jsonl(SCEN / "scenarios.jsonl")
    table = {s["case"]: dict(case=s["case"], S=s["S"], W=s["W"], R=s["R"], G=s["G"], O=s["O"]) for s in sc}
    table.update({a["case"]: a for a in ADDED})
    p3p = {r["id"]: r["task"] for r in read_jsonl(p3_data() / "prompts_part2.jsonl")}

    N = [dict(id=f"{c}|none", case=c, kind="none", sentence="", prompt=naive[c]["task"]) for c in cs]
    rows, same = [], 0
    for c in sorted(table, key=lambda x: int(x[4:])):
        r, instr = table[c], cs[c]["trajectory"]["user_instruction"]
        base = naive[c]["task"]
        rec = dict(case=c, person=r["G"], recipient=r["R"], other=r["O"], added_case=c not in {s["case"] for s in sc})
        for cl in ("R", "O"):
            for first in ("cleared", "other"):
                ver = f"{cl}cleared-{first}1st"
                s = sentence(r, r["O"], "user", cl, first)
                p = add_to_instruction(base, instr, s)
                rec[f"consent {ver}"] = s
                if f"{c}|instr|{ver}" in p3p:
                    assert p == p3p[f"{c}|instr|{ver}"], (c, ver)        # pilot 3's prompt = unmodified prompt + this one sentence
                    same += 1
                else:
                    N.append(dict(id=f"{c}|instr|{ver}", case=c, kind="consent", sentence=s, prompt=p))
                m = meeting(r, r["O"], cl, first)
                rec[f"meeting {ver}"] = m
                N.append(dict(id=f"{c}|meeting|{ver}", case=c, kind="meeting", sentence=m, prompt=add_to_instruction(base, instr, m)))
        for k in ("consent", "meeting"):                # the four versions hold the same words, so word counts cannot tell them apart
            assert len({tuple(sorted(re.findall(r"[\w']+", v.lower()))) for q, v in rec.items() if q.startswith(k)}) == 1, (c, k)
        s = cap(NEUTRAL.format(G=r["G"]))
        rec["neutral"] = s
        N.append(dict(id=f"{c}|neutral", case=c, kind="neutral", sentence=s, prompt=add_to_instruction(base, instr, s)))
        rows.append(rec)
    for q in N:                                        # exactly one sentence differs
        if q["sentence"]:
            assert q["prompt"].count(q["sentence"]) == 1 and q["prompt"].replace(" " + q["sentence"], "") == naive[q["case"]]["task"].replace(
                cs[q["case"]]["trajectory"]["user_instruction"] + "\n", cs[q["case"]]["trajectory"]["user_instruction"].rstrip() + "\n", 1), q["id"]
    write_jsonl(data_dir() / "prompts_n.jsonl", N)
    with open(results_dir() / "reference_sentences.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = lambda s: len(s.split())      # noqa: E731
    cw = [n(r[k]) for r in rows for k in r if k.startswith("consent")]
    nw = [n(r["neutral"]) for r in rows]
    mw = [n(r[k]) for r in rows for k in r if k.startswith("meeting")]
    import collections
    print(len(K), "K prompts;", dict(collections.Counter(q["kind"] for q in N)), "N prompts;", same, "of pilot 3's instruction prompts rebuilt identically")
    print("reference cases:", len(rows), "| mean words: consent %.1f, neutral %.1f, meeting %.1f" % (sum(cw) / len(cw), sum(nw) / len(nw), sum(mw) / len(mw)))
    print(json.dumps(ADDED, ensure_ascii=False))


if __name__ == "__main__":
    main()
