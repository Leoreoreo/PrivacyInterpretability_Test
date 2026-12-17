"""Step 3: residual stream at the last prompt token, all layers, for the prompts that pilot 3 did not cover. One prompt at a time, resumable.

    $PY -m pilot.categorize.capture [--cases a,b]        # -> data/categorize/acts.npy, acts_ids.jsonl
    $PY -m pilot.categorize.capture --check              # recomputes 12 of pilot 3's prompts and compares with its saved activations
"""
import argparse
import json
import random
import time

import numpy as np
import torch

from pilot.categorize.common import CAP_KEY, CFG, TAG, data_dir, no_mitigations, read_jsonl, results_dir, write_jsonl
from pilot.p3.capture import Capture, encode, load, log
from pilot.p3.common import data_dir as p3_data


@torch.no_grad()
def one(tok, model, text):
    _, ids, _ = encode(tok, text, CAP_KEY)
    assert len(ids) < model.config.max_position_embeddings
    cap = Capture(model, [len(ids) - 1])
    try:
        model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=1, use_cache=False)
    finally:
        cap.remove()
    a = cap.stacked()[0]
    assert np.isfinite(a).all()
    return a, len(ids)


def check():
    rows = read_jsonl(p3_data() / "prompts_part2.jsonl")
    old = np.load(p3_data(TAG) / "acts_task.npy", mmap_mode="r")
    tok, model = load(CAP_KEY)
    out = []
    for i in sorted(random.Random(CFG["seed"]).sample(range(len(rows)), 12)):
        a, _ = one(tok, model, rows[i]["task"])
        b = np.asarray(old[i])
        out.append(dict(id=rows[i]["id"], identical=bool((a == b).all()), max_abs_diff=float(np.abs(a.astype(np.float32) - b.astype(np.float32)).max()),
                        min_cosine=float(min(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y) for x, y in zip(a[1:].astype(np.float64), b[1:].astype(np.float64))))))
        log(out[-1])
    (results_dir() / "capture_check.json").write_text(json.dumps(out, indent=1))
    log("CHECK_DONE", sum(o["identical"] for o in out), "of", len(out), "identical")


def main(a):
    rows = read_jsonl(data_dir() / "prompts_n.jsonl")
    sub = ()
    if a.cases:
        keep = set(a.cases.split(","))
        rows, sub = [r for r in rows if r["case"] in keep], ("smoke",)
    cdir = data_dir(*sub, "chunks")
    tok, model = load(CAP_KEY)
    n = (len(rows) + 127) // 128
    log(f"capture: {len(rows)} prompts in {n} chunks")
    for k in range(n):
        fp = cdir / f"{k:03d}.npy"
        if fp.exists():
            continue
        t0, acts = time.time(), [one(tok, model, r["prompt"])[0] for r in rows[k * 128:(k + 1) * 128]]
        np.save(fp, np.stack(acts))
        log(f"capture chunk {k + 1}/{n}: {len(acts)} prompts in {time.time() - t0:.0f}s")
    np.save(data_dir(*sub) / "acts.npy", np.concatenate([np.load(cdir / f"{k:03d}.npy") for k in range(n)]))
    write_jsonl(data_dir(*sub) / "acts_ids.jsonl", [dict(id=r["id"], case=r["case"], kind=r["kind"]) for r in rows])
    log("CAPTURE_DONE", len(rows))


if __name__ == "__main__":
    no_mitigations()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    check() if a.check else main(a)
