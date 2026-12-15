import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CFG = yaml.safe_load(open(ROOT / "configs" / "pilot2.yaml"))
os.environ.setdefault("HF_HOME", CFG["hf_home"])
SCEN_PATH = ROOT / "scenarios" / "pilot2" / "scenarios.jsonl"


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def write_jsonl(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_scenarios():
    return read_jsonl(SCEN_PATH)


def data_dir(tag):
    d = ROOT / "data" / "pilot2" / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_dir(tag=None):
    d = ROOT / "results" / "pilot2" / (tag or "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def figures_dir():
    d = ROOT / "figures" / "pilot2"
    d.mkdir(parents=True, exist_ok=True)
    return d
