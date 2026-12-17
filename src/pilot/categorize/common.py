"""Paths, configuration and the rule that steps 1 to 4 never open a file with mitigation outputs."""
import os
import re
import sys

import yaml

from pilot.p3.common import ROOT, SCEN, load_cases, read_jsonl, write_jsonl  # noqa: F401

CFG = yaml.safe_load(open(ROOT / "configs" / "categorize.yaml"))
KEY, TAG = CFG["model"], CFG["tag"]
CAP_KEY = KEY                                              # same key in pilot 3's config (tokenizer settings, dtype)
FORBIDDEN = re.compile(r"data/stage1/[^/]+/(main|label|smoke[^/]*)(/|$)|data/stage1/judge_|results/stage1/[^/]+/per_|results/stage1/part_|results/categorize/(step5|per_case_none|effects)")


def _d(*parts):
    d = ROOT.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def data_dir(*p):
    return _d("data", "categorize", *p)


def results_dir(*p):
    return _d("results", "categorize", *p)


def figures_dir():
    return _d("figures", "categorize")


def no_mitigations():
    """From here on, opening any file that holds mitigation outputs or their scores raises an error."""
    def hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            p = os.path.abspath(os.fsdecode(args[0]))
            if FORBIDDEN.search(p):
                raise PermissionError(f"steps 1 to 4 must not open {p}")
    sys.addaudithook(hook)


def case_num(c):
    return int(c[4:])


def pairs():
    """case -> pilot 3 pair (partners share names and must share a fold); the three added cases from reference.json."""
    import json
    p = {s["case"]: s["pair"] for s in read_jsonl(SCEN / "scenarios.jsonl")}
    p.update({c: r["pair"] for c, r in json.load(open(results_dir() / "added_cases.json")).items()})
    return p


def schemes():
    """Schemes that power.py, step 5 and its figures may use. The specification: if G2 or G3 fails, only the behavioral categories."""
    import json
    s = json.load(open(results_dir() / "gates.json"))["summary"]
    return ("internal", "behavioral") if s["comparable"] else ("behavioral",)
