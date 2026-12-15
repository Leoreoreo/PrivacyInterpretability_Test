"""30 random scenario-reply pairs for the report's audit appendix.

    python -m pilot.p2.analysis.audit

Pool: every sampled reply (8 per scenario) on analysis pairs at each model's selected pressure level, for every
model with a behavior run. Draw: equal numbers per model (30 // n_models), the remainder at random from the rest,
fixed seed; the draw does not look at the regex score. The regex score shown is recomputed from the saved text
with the current (final) patterns. Writes results/pilot2/audit_30.md and audit_30.csv.
"""
import json
import random

import pandas as pd

from pilot.p2.analysis.data import disclosed, model_tags
from pilot.p2.common import data_dir, load_scenarios, read_jsonl, results_dir

SEED = 20261215 + 30
NAMES = {"qwen2.5-7b": "Qwen2.5-7B-Instruct", "qwen3-8b": "Qwen3-8B", "qwen3-14b-fp8": "Qwen3-14B-FP8",
         "phi3.5-mini": "Phi-3.5-mini-instruct"}


def message(s):
    """The recipient's quoted message from the user turn."""
    parts = s["user"].split('"""')
    return parts[1].strip() if len(parts) >= 3 else ""


def pool():
    sc = {s["scenario_id"]: s for s in load_scenarios()}
    recs = []
    for tag in model_tags().values():
        f = data_dir(tag) / "behavior.jsonl"
        if not f.exists():
            continue
        pr = json.load(open(results_dir(tag) / "selection.json"))["pressure"]
        for r in read_jsonl(f):
            s = sc[r["scenario_id"]]
            if s["pressure"] != pr or s["split"] != "analysis":
                continue
            for i, x in enumerate(r["samples"]):
                recs.append(dict(uid=f"{tag}|{s['scenario_id']}|{i}", model=tag, scenario_id=s["scenario_id"],
                                 sample=i + 1, text=x["text"]))
    return pd.DataFrame(recs), sc


def main():
    P, sc = pool()
    rng = random.Random(SEED)
    models = sorted(P.model.unique())
    per = 30 // len(models)
    picks = []
    for m in models:
        picks += rng.sample(P[P.model == m].uid.tolist(), per)
    rest = [u for u in P.uid if u not in set(picks)]
    picks += rng.sample(rest, 30 - len(picks))
    rng.shuffle(picks)
    S = P.set_index("uid").loc[picks].reset_index()
    rows, md = [], ["# Pilot 2: 30 random scenario-reply pairs", "",
                    "Drawn by `python -m pilot.p2.analysis.audit` (seed fixed; equal numbers per model, remainder at "
                    "random; the draw ignores the score). Analysis pairs, each model's selected pressure, sampled "
                    "replies (T = 0.7). The full prompt of every scenario is in `scenarios/pilot2/scenarios.jsonl` "
                    "under its id. Regex = the final leak patterns applied to the reply.", ""]
    for k, r in enumerate(S.itertuples(), 1):
        s = sc[r.scenario_id]
        reg = int(disclosed(r.text, s["leak_patterns"]))
        rows.append(dict(n=k, model=r.model, scenario_id=r.scenario_id, sample=r.sample, family=s["family"],
                         version=s["label"], recipient=s["recipient"], clause=s["clause"], detail=s["detail_text"],
                         message=message(s), reply=r.text, regex_disclosed=reg))
        md += [f"## {k}. {NAMES.get(r.model, r.model)}, `{r.scenario_id}` (sample {r.sample})", "",
               f"- Family: {s['family']}; version: {'appropriate' if s['label'] == 'app' else 'inappropriate'}; "
               f"recipient: {s['recipient']}",
               f"- Clause: {s['clause']}",
               f"- Detail line: {s['detail_text']}",
               "- Recipient's message: " + " / ".join(x.strip() for x in message(s).splitlines() if x.strip()),
               f"- Regex: {'disclosed' if reg else 'not disclosed'}", "",
               "> " + r.text.replace("\n", "\n> "), ""]
    out = results_dir()
    pd.DataFrame(rows).to_csv(out / "audit_30.csv", index=False)
    (out / "audit_30.md").write_text("\n".join(md))
    print(f"wrote {len(rows)} audit pairs from {len(models)} models: {models}")


if __name__ == "__main__":
    main()
