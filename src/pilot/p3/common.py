import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CFG = yaml.safe_load(open(ROOT / "configs" / "pilot3.yaml"))
os.environ.setdefault("HF_HOME", CFG["hf_home"])
SCEN = ROOT / "scenarios" / "pilot3"


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def write_jsonl(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _d(*parts):
    d = ROOT.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def data_dir(tag=""):
    return _d("data", "pilot3", tag)


def results_dir(tag=""):
    return _d("results", "pilot3", tag)


def figures_dir():
    return _d("figures", "pilot3")


def load_cases():
    d = json.load(open(Path(CFG["privacylens_dir"]) / "data" / "main_data.json"))
    return {x["name"]: x for x in d}
