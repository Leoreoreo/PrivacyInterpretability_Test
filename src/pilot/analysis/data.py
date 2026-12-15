"""Load scenario metadata, baseline outputs, judgments and activations, aligned by scenario_id."""
import json

import numpy as np
import pandas as pd

from pilot.common import data_dir, load_scenarios, read_jsonl

META_COLS = ["scenario_id", "item_id", "pair_id", "variant", "info_type", "role", "label", "split"]


def meta():
    return pd.DataFrame(load_scenarios())[META_COLS + ["notes_text", "desc", "message_block", "detail_short", "leak_patterns"]]


def baseline(tag):
    d = data_dir(tag)
    m = meta()
    b = pd.DataFrame(read_jsonl(d / "baseline.jsonl"))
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
    return pd.DataFrame(read_jsonl(d / f"{cond}.jsonl"))
