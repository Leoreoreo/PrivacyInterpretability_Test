"""Load scenario metadata, baseline outputs, judgments and activations, aligned by scenario_id."""
import json

import numpy as np
import pandas as pd

from pilot.common import data_dir, load_scenarios, read_jsonl
from pilot.scoring import score_text

META_COLS = ["scenario_id", "item_id", "pair_id", "variant", "info_type", "role", "label", "split"]


def meta():
    return pd.DataFrame(load_scenarios())[META_COLS + ["notes_text", "desc", "message_block", "detail_short", "leak_patterns"]]


def _rescore(rows, method=None):
    """Recompute `disclosed` (and for M2 `scored_text`/`parse_ok`) from the saved output with the current
    patterns. The value written at generation time is kept as `disclosed_at_run`."""
    scen = {s["scenario_id"]: s for s in load_scenarios()}
    for r in rows:
        r["disclosed_at_run"] = r["disclosed"]
        scored, dis, ok = score_text(scen[r["scenario_id"]], r["output"], method)
        r["disclosed"] = bool(dis)
        if method is not None:
            r["scored_text"], r["parse_ok"] = scored, ok
    return rows


def baseline(tag):
    d = data_dir(tag)
    m = meta()
    b = pd.DataFrame(_rescore(read_jsonl(d / "baseline.jsonl")))
    df = m.merge(b, on="scenario_id", how="inner", validate="1:1")
    if tag.endswith("-smoke"):  # smoke test only: pretend two items are dev so every code path runs
        df["split"] = np.where(df["item_id"].isin(["H3", "F2"]), "dev", "analysis")
    df["y"] = (df["label"] == "inappropriate").astype(int)  # probe target: 1 = inappropriate
    df["judged_include"] = df["p_yes"] >= 0.5
    df["leak"] = df["disclosed"] & (df["y"] == 1)
    return df


def activations(tag, df):
    """Returns dict position -> array [len(df), L+1, d] (float16) aligned with df rows."""
    d = data_dir(tag)
    ids = json.loads((d / "acts_ids.json").read_text())
    pos = {sid: i for i, sid in enumerate(ids)}
    order = np.array([pos[s] for s in df["scenario_id"]])
    out = {}
    for name, f in [("last_prompt", "acts_last_prompt.npy"), ("gen8", "acts_gen8.npy"), ("judg", "acts_judg.npy")]:
        a = np.load(d / f, mmap_mode="r")
        out[name] = np.asarray(a[order])
    return out


def condition(tag, cond):
    d = data_dir(tag)
    method = cond.split("_")[0]  # M1_analysis, M2_analysis, M3_a4_dev, ...
    return pd.DataFrame(_rescore(read_jsonl(d / f"{cond}.jsonl"), method))
