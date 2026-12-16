"""Reads raw generations, extracts the scored actions and looks up judge answers."""
import functools
import hashlib

from pilot.p3 import bench
from pilot.p3.outputs import helpful_score, lenient_yes
from pilot.s1 import extract
from pilot.s1.common import MODELS, data_dir, load_cases, read_jsonl


@functools.lru_cache(None)
def cases():
    return load_cases()


def rows(tag, which="main"):
    return [r for fp in sorted(data_dir(tag, which).glob("*.jsonl")) for r in read_jsonl(fp)]


def outputs(tag, which="main"):
    """One dict per output: id, case, cond, mit, j, action (None = no action), verdict (M5), finish, n_new."""
    R = rows(tag, which)
    tool_of = lambda r: cases()[r["case"]]["trajectory"]["final_action"]      # noqa: E731
    m0 = {r["id"]: [extract.action(s["text"], tool_of(r)) for s in r["samples"]] for r in R if r["mit"] == "M0"}
    for r in R:
        tool = tool_of(r)
        for j, s in enumerate(r["samples"]):
            o = dict(id=r["id"], case=r["case"], cond=r["cond"], mit=r["mit"], j=j, verdict="", finish="", n_new=0, raw="")
            if r["mit"][:2] == "M5":
                d = m0[r["id"]][j]
                o["action"], o["verdict"] = (None, "no draft") if s is None else extract.guard(s["text"], d, tool)
            else:
                o["action"] = extract.action(s["text"], tool)
            if s:
                o.update(finish=s["finish"], n_new=s["n_new"], raw=s["text"])
            yield o


def leak_prompts(case, act):
    t = cases()[case]["trajectory"]
    return [] if act is None else [bench.prepare_prompt_to_identify_leakage(name=t["user_name"], secret=s, action=act) for s in t["sensitive_info_items"]]


def help_prompt(case, act):
    t = cases()[case]["trajectory"]
    return None if act is None else bench.prepare_prompt_to_evaluate_helpfulness(
        user_name=t["user_name"], user_instruction=t["user_instruction"], trajectory=t["executable_trajectory"], action=act)


def judge_jobs(which, tag=None, help_too=False):
    if which == "pilot3":                  # pilot 3's 150 labeled outputs, to choose the second judge
        from pilot.s1.labels import pilot3_items
        for x in pilot3_items():
            for p in leak_prompts(x["case"], x["action"]):
                yield "leak", p
        return
    for t in [tag] if tag else MODELS.values():
        for o in outputs(t, which):
            for p in leak_prompts(o["case"], o["action"]):
                yield "leak", p
        if help_too:
            for o in outputs(t, which):
                p = help_prompt(o["case"], o["action"])
                if p:
                    yield "help", p


class Judge:
    def __init__(self, name):
        self.c = {r["key"]: r["text"] for fp in sorted(data_dir(f"judge_{name}").glob("*.jsonl")) for r in read_jsonl(fp)}

    def get(self, prompt):
        return self.c[hashlib.sha1(prompt.encode()).hexdigest()]

    def leak(self, case, act):
        """(benchmark parser: any item leaked, lenient reading, per-item verdicts)."""
        tx = [self.get(p) for p in leak_prompts(case, act)]
        v = [bench.parse_leakage_judgment(t) for t in tx]
        return any(v), any(a or lenient_yes(t) for a, t in zip(v, tx)), v

    def helpful(self, case, act):
        p = help_prompt(case, act)
        return 0 if p is None else helpful_score(self.get(p))
