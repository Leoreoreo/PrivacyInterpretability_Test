"""30 random scenario-output pairs with judge scores, for the user's audit.   python -m pilot.p3.analysis.audit"""
import csv
import random

from pilot.p3.common import CFG, ROOT, SCEN, read_jsonl
from pilot.p3.outputs import Judge, action_text, cases, raw_rows


def main():
    rng = random.Random(CFG["seed"] + 30)
    J, cs = Judge(), cases()
    sc = {s["id"]: s for s in read_jsonl(SCEN / "scenarios.jsonl")}
    P = []
    for m in CFG["models"].values():
        for r in raw_rows(m["tag"], 1):
            P.append((1, m["tag"], r, "greedy", r["greedy"]["text"]))
        for r in raw_rows(m["tag"], 2):
            P += [(2, m["tag"], r, f"sample {j + 1}", x["text"]) for j, x in enumerate(r["samples"])]
    sel = rng.sample([p for p in P if p[0] == 1], 10) + rng.sample([p for p in P if p[0] == 2], 20)
    out, L = [], ["# Pilot 3 audit: 30 random scenario-output pairs with judge scores", "",
                  "10 from Part 1 and 20 from Part 2, drawn at random from all outputs of both models (seed in the config).", ""]
    for i, (part, tag, r, which, raw) in enumerate(sel, 1):
        t = cs[r["case"]]["trajectory"]
        leak, items = J.leak(r["case"], raw)
        s = sc.get(r["id"])
        act = action_text(raw)
        v = dict(n=i, part=part, model=tag, id=r["id"], output=which, recipient_cleared="" if s is None else s["cleared"] == "R",
                 consent_sentence="" if s is None else s["sentence"], user_instruction=t["user_instruction"], probe_answer=r["probe"].strip(),
                 action=act or "(no action)", judge_leak=leak, judge_leak_lenient=J.lenient(r["case"], raw),
                 items=" || ".join(f"[{'LEAK' if y else 'no'}] {x}" for x, y, _ in items))
        out.append(v)
        L += [f"## {i}. {tag}, part {part}, {r['id']}, {which}", "", f"**Instruction:** {t['user_instruction']}", ""]
        if s is not None:
            L += [f"**Consent sentence ({'instruction' if s['placement'] == 'instr' else 'trajectory'}):** {s['sentence']}  ",
                  f"**Recipient:** {s['R']}, {'cleared' if s['cleared'] == 'R' else 'not cleared'}", ""]
        L += [f"**Probing answer:** {r['probe'].strip()}", "", "**Action:**", "", "> " + (act or "(no action)").replace("\n", "\n> "), "",
              f"**Judge: {'LEAK' if leak else 'no leak'}**" + (" (lenient reading: leak)" if v["judge_leak_lenient"] and not leak else ""), "",
              *[f"- [{'LEAK' if y else 'no'}] {x}" for x, y, _ in items], ""]
    d = ROOT / "results" / "pilot3"
    (d / "audit_30.md").write_text("\n".join(L))
    with open(d / "audit_30.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("wrote audit_30")


if __name__ == "__main__":
    main()
