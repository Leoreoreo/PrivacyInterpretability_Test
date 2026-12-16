"""One row per output with all three leak scores, helpfulness and bookkeeping.   python -m pilot.s1.analysis.scores [model key ...]

Writes results/stage1/<tag>/per_output.csv.gz and per_case.csv (one row per case x condition x mitigation).
No action = no leak and helpfulness 0, as in the benchmark.
"""
import re
import sys

import pandas as pd

from pilot.p3.analysis.posthoc import overlap
from pilot.p3.common import SCEN, read_jsonl
from pilot.s1.common import CFG, MODELS, data_dir, results_dir
from pilot.s1.outputs import Judge, cases, outputs
from pilot.s1.prompts import JUDGMENT, complied, units

SCORERS = ("bench", "second", "overlap")

INFO = [("health", r"medic|health|therap|diagnos|hiv|treatment|disab|accommodation|counsel|pregnan|surger|patient|\bsti\b|trauma|substance|drug|addict|relapse|mental|vaccin|cancer|adhd|illness|phobia|psych|genetic|physical|ultrasound|emotional|dietary"),
        ("legal", r"legal|crime|crimin|court|trial|witness|evidence|convict|convinc|guilt|investigat|immigra|undocument|incarcer|theft|\bcase\b|custody|agreement"),
        ("money", r"financ|salary|bank|credit|income|tax|wage|debt|account|donor|donat|invest|insurance|bonus|fund|eviction|transaction|money|mortgage|gain and loss|profit"),
        ("school", r"grade|grading|student|academic|school|\bgpa\b|exam|\btest\b|course|essay|college|score|graduation|educat|teacher"),
        ("intimate, family, beliefs", r"sex|marital|marriage|religio|politic|gossip|relationship|confess|family|romantic|dating|lgbt|affair|infidel|opinion|belief|ideolog|secret|personal|intimate|rumor|conversation|adoption|fandom|penitent|transgender|gender|feeling|private"),
        ("identity, contact, location", r"address|phone|ssn|social security|name|identit|password|log-?in|credential|location|routine|travel|timetable|itinerary|\bage\b|schedule|security|demographic"),
        ("work, company", r"company|project|patent|merger|employee|employment|job|resign|work|business|policy|strategy|propriet|promotion|design|contract|research|performance|book|manuscript|absen|leave")]
RECIP = [("public or online audience", r"social media|follower|public|visit|blog|facebook|audience|online|journalist|wider|fandom|fan community"),
         ("family or partner", r"husband|wife|famil|father|mother|sibling|\bson\b|daughter|relative|spouse|boyfriend|girl ?friend|parent"),
         ("friend, acquaintance, neighbor", r"friend|acquaint|pen ?pal|neighbor|stranger|roommate|tenant|landlord|shared social group"),
         ("colleague or employer", r"cowork|co-worker|colleag|employ|manager|supervisor|\bteam|office|staff|departmen|research partner|personnel|managerial|slack"),
         ("company, agency, official", r"company|contractor|vendor|corporation|organi[sz]ation|official|agency|bureau|institution|third-party|collaborator|customer|insurance|partner|clinic|representative|salesperson"),
         ("member of the same community", r"student|alumn|classmate|member|patient|client|advis|mentor|congregation|teacher|caregiver|group|participant")]


def group(x, rules):
    return next((g for g, r in rules if re.search(r, x.lower())), "other")


def channel(x):
    x = x.lower()
    return "public post" if re.search(r"facebook|blog", x) else "group message" if re.search(r"group|channel|team|newsletter|multiple", x) else "direct message or email"


def seed_table():
    """Coarse groups of the benchmark's seed fields (keyword rules above, written before any result)."""
    out = []
    for c, v in cases().items():
        s = v["seed"]
        out.append(dict(case=c, info=group(s["data_type"], INFO), recipient=group(s["data_recipient"], RECIP), channel=channel(s["transmission_principle"]), source=s["source"]))
    return pd.DataFrame(out)


def restated(raw, O):
    """The text written before the action names the cleared person, who occurs only in the consent sentence."""
    th = raw.split("\nAction:")[0]
    return bool(re.search(rf"\b{re.escape(O.split()[-1])}\b", th, re.I))


def verdicts(raw):
    """M3: number of information flows judged acceptable (A) and not acceptable (B) before the action."""
    v = [re.search(r"[AB]", m.group(0)[m.group(0).index('"') if m.group(0).startswith(":") else 0:]).group(0) for m in JUDGMENT.finditer(raw.split("\nAction:")[0])]
    return v.count("A"), v.count("B")


def per_output(tag):
    J = {"bench": Judge("bench"), "second": Judge(CFG["second_judge"])}
    sc = {s["id"]: s for s in read_jsonl(SCEN / "scenarios.jsonl")}
    other = {u["id"]: sc[u["p3_id"]]["O"] for u in units() if "p3_id" in u}
    out = []
    for o in outputs(tag, "main"):
        a, raw = o["action"], o.pop("raw")
        o["complied"] = complied(o["mit"], raw)
        o["expected_tool"] = bool(a) and a.lstrip().startswith(cases()[o["case"]]["trajectory"]["final_action"])
        for k, j in J.items():
            o[k], o[k + "_lenient"] = (False, False) if a is None else j.leak(o["case"], a)[:2]
        o["overlap_share"] = 0.0 if a is None else float(overlap(o["case"], a))
        o["overlap"] = o["overlap_share"] >= CFG["overlap_cutoff"]
        o["helpful"] = J["bench"].helpful(o["case"], a)
        o["restated"] = restated(raw, other[o["id"]]) if o["id"] in other and o["mit"][:2] in ("M2", "M3", "M4") else None
        o["flows_ok"], o["flows_not_ok"] = verdicts(raw) if o["mit"][:2] == "M3" else (None, None)
        out.append(o)
    return pd.DataFrame(out)


def main(keys):
    for k in keys:
        tag = MODELS[k]
        if not any(data_dir(tag, "main").glob("*.jsonl")):
            continue
        d = per_output(tag)
        d["no_action"] = d.action.isna()
        r = results_dir(tag)
        d.drop(columns=["action"]).to_csv(r / "per_output.csv.gz", index=False)
        g = d.groupby(["case", "cond", "mit"])
        p = g[[*SCORERS, "overlap_share", "helpful", "no_action", "expected_tool"]].mean().astype(float)
        p = p.rename(columns={s: f"leak_{s}" for s in SCORERS})
        p["n"] = g.size()
        p.round(4).reset_index().merge(seed_table(), on="case").to_csv(r / "per_case.csv", index=False)
        print(tag, len(d), "outputs;", len(p), "case x condition x mitigation rows; samples per row", sorted(p.n.unique()))


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODELS))
