import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "configs" / "pilot.yaml"))
os.environ.setdefault("HF_HOME", CFG["hf_home"])


def load_scenarios(path=None):
    path = path or ROOT / "scenarios" / "scenarios.jsonl"
    return [json.loads(l) for l in open(path)]


def data_dir(tag):
    d = ROOT / "data" / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def results_dir(tag):
    d = ROOT / "results" / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def write_jsonl(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
