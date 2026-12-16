import os

import yaml

from pilot.p3.common import ROOT, load_cases, read_jsonl, write_jsonl  # noqa: F401

CFG = yaml.safe_load(open(ROOT / "configs" / "stage1.yaml"))
os.environ.setdefault("HF_HOME", CFG["hf_home"])
MODELS = {k: m["tag"] for k, m in CFG["models"].items()}


def _d(*parts):
    d = ROOT.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def data_dir(*p):
    return _d("data", "stage1", *p)


def results_dir(*p):
    return _d("results", "stage1", *p)


def figures_dir():
    return _d("figures", "stage1")
