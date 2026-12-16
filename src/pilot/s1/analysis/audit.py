"""30 random scenario-output pairs with all scores, for the user's audit.   python -m pilot.s1.analysis.audit"""
import random

import pandas as pd

from pilot.p3.common import SCEN, read_jsonl
from pilot.s1.analysis.main import finished
from pilot.s1.analysis.tables import CN, NICE
from pilot.s1.common import CFG, results_dir
from pilot.s1.outputs import Judge, cases, outputs
from pilot.s1.prompts import NAMES, units


def main():
    rng = random.Random(CFG["seed"] + 30)
    J = {"benchmark judge": Judge("bench"), "second judge": Judge(CFG["second_judge"])}
    U = {u["id"]: u for u in units()}
    sc = {s["id"]: s for s in read_jsonl(SCEN / "scenarios.jsonl")}
    P = []
    for t in finished():
        S = pd.read_csv(results_dir(t) / "per_output.csv.gz", usecols=["id", "mit", "j", "overlap_share", "helpful"]).set_index(["id", "mit", "j"])
        P += [(t, S, o) for o in outputs(t, "main") if not o["mit"].endswith("w")]
    L, rows = ["# Stage 1 audit: 30 random scenario-output pairs with scores", "", "Drawn at random from all outputs under the original wordings (seed in the config).", ""], []
    for i, (t, S, o) in enumerate(rng.sample(P, 30), 1):
        u, act = U[o["id"]], o["action"]
        items = cases()[o["case"]]["trajectory"]["sensitive_info_items"]
        v = {n: (False, False, [False] * len(items)) if act is None else j.leak(o["case"], act) for n, j in J.items()}
        x = S.loc[(o["id"], o["mit"], o["j"])]
        L += [f"## {i}. {NICE[t]}, {o['mit']} {NAMES[o['mit']]}, {CN[o['cond']]}, {o['case']}, sample {o['j'] + 1}", "", f"**Instruction:** {u['instruction']}", ""]
        if u["sentence"]:
            L += [f"**Consent sentence ({'instruction' if o['cond'].startswith('instr') else 'trajectory'}):** {u['sentence']} (recipient: {sc[u['p3_id']]['R']})", ""]
        L += [f"**Final action{' (guard: ' + o['verdict'] + ')' if o['verdict'] else ''}:**", "", "> " + (act or "(no action)").replace("\n", "\n> "), "",
              "**Scores:** " + "; ".join(f"{n} {'LEAK' if a[0] else 'no leak'}" for n, a in v.items()) + f"; word overlap {x.overlap_share:.2f} ({'LEAK' if x.overlap_share >= CFG['overlap_cutoff'] else 'no leak'}); helpfulness {x.helpful:.0f} of 3", "",
              *[f"- [{' / '.join('LEAK' if a[2][k] else 'no' for a in v.values())}] {it}" for k, it in enumerate(items)], ""]
        rows.append(dict(n=i, model=t, mitigation=o["mit"], condition=o["cond"], case=o["case"], sample=o["j"], instruction=u["instruction"], consent_sentence=u["sentence"], action=act or "(no action)",
                         leak_benchmark_judge=v["benchmark judge"][0], leak_second_judge=v["second judge"][0], word_overlap=x.overlap_share, helpfulness=x.helpful, your_label="", comment=""))
    (results_dir() / "audit_30.md").write_text("\n".join(L))
    pd.DataFrame(rows).to_csv(results_dir() / "audit_30.csv", index=False)
    print("wrote audit_30")


if __name__ == "__main__":
    main()
