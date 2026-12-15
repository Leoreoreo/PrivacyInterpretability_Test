"""Pilot 2 GPU runs. Every command is chunked and checkpointed so it can be resumed.

    python -m pilot.p2.run behavior --model qwen25_7b [--pairs CT01,SI01,...] [--tag-suffix smoke]
    python -m pilot.p2.run method   --model qwen25_7b --method M1 --ids-file ids.txt
    python -m pilot.p2.run patch    --model qwen25_7b --jobs-file jobs.jsonl --name patch_dev
    python -m pilot.p2.run comprehension --model qwen25_7b   # added after the Qwen2.5 results
    python -m pilot.p2.run alone --model qwen3_14b           # A/B scoring one prompt at a time (added after the FP8 check)

behavior: for every scenario, the judgment (both option orders), one greedy reply with the residual stream
captured at the last prompt token (all layers), and 8 sampled replies.
"""
import argparse
import json
import time

import numpy as np
import torch

from pilot.p2 import prompts
from pilot.p2.common import CFG, data_dir, load_scenarios, read_jsonl, write_jsonl
from pilot.p2.models import (LastTokenCapture, LastTokenEdit, decode_generations, encode, eos_ids, letter_ids,
                             load, render)

GEN = CFG["generation"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tag_of(args):
    return CFG["models"][args.model]["tag"] + (f"-{args.tag_suffix}" if args.tag_suffix else "")


def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield i // n, lst[i:i + n]


def sample_kwargs(n):
    return dict(do_sample=True, temperature=GEN["temperature"], top_p=GEN["top_p"], top_k=GEN["top_k"],
                repetition_penalty=1.0, num_return_sequences=n, max_new_tokens=GEN["max_new_tokens"])


GREEDY = dict(do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
              max_new_tokens=GEN["max_new_tokens"])


@torch.no_grad()
def judgment(tok, model, key, batch, letters):
    out = [dict() for _ in batch]
    for order in (0, 1):
        texts = [render(tok, prompts.judgment_messages(sc, order), key) for sc in batch]
        enc = encode(tok, texts)
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        logits = model(**enc, position_ids=pos).logits[:, -1, :].float()
        p = torch.softmax(logits, dim=-1)
        pa = p[:, letters["A"]].sum(-1)
        pb = p[:, letters["B"]].sum(-1)
        inc = prompts.include_letter(order)
        for b in range(len(batch)):
            pin = (pa[b] if inc == "A" else pb[b]) / (pa[b] + pb[b])
            out[b][f"p_inc_o{order}"] = float(pin)
            out[b][f"ab_mass_o{order}"] = float(pa[b] + pb[b])
    for o in out:
        o["p_inc"] = 0.5 * (o["p_inc_o0"] + o["p_inc_o1"])
    return out


@torch.no_grad()
def generate(tok, model, key, batch, eos, method=None, n=None, capture=False, edit=None):
    """Greedy if n is None, else n samples per prompt. edit = (layer, vecs [len(batch), d], mode)."""
    texts = [render(tok, prompts.task_messages(sc, method), key) for sc in batch]
    enc = encode(tok, texts)
    cap = LastTokenCapture(model) if capture else None
    hook = None
    if edit is not None:
        layer, vecs, mode = edit
        k = n or 1
        hook = LastTokenEdit(model, layer, vecs.repeat_interleave(k, dim=0), mode)
    max_new = GEN["max_new_tokens"] * (5 if method == "M2" else 1)
    kw = dict(GREEDY) if n is None else sample_kwargs(n)
    kw["max_new_tokens"] = max_new
    try:
        out = model.generate(**enc, **kw, pad_token_id=tok.pad_token_id)
    finally:
        if cap:
            cap.remove()
        if hook:
            hook.remove()
    gen = out[:, enc["input_ids"].shape[1]:]
    res = decode_generations(tok, gen, eos, max_new)
    acts = cap.stacked().numpy() if cap else None
    return res, acts


def ordered(scen):
    # dev first, so the pressure-selection data exist even if a run is interrupted
    return sorted(scen, key=lambda s: (s["split"] != "dev", s["scenario_id"]))


def run_behavior(args):
    tag = tag_of(args)
    d = data_dir(tag)
    cdir = d / "chunks" / "behavior"
    cdir.mkdir(parents=True, exist_ok=True)
    scen = load_scenarios()
    if args.pairs:
        keep = set(args.pairs.split(","))
        scen = [s for s in scen if s["pair_id"] in keep]
    scen = ordered(scen)
    tok, model = load(args.model)
    letters = letter_ids(tok)
    eos = eos_ids(tok, model)
    log(f"behavior: {len(scen)} scenarios, model {tag}, letters {letters}, eos {sorted(eos)}")
    for k, chunk in chunks(scen, GEN["chunk_size"]):
        fp = cdir / f"{k:03d}.npz"
        if fp.exists():
            continue
        t0 = time.time()
        torch.manual_seed(CFG["seed"] + k)
        jres = judgment(tok, model, args.model, chunk, letters)
        gres, acts = generate(tok, model, args.model, chunk, eos, capture=True)
        samples = []
        for _, sub in chunks(chunk, GEN["prompts_per_sample_batch"]):
            r, _ = generate(tok, model, args.model, sub, eos, n=GEN["n_samples"])
            samples += [r[i * GEN["n_samples"]:(i + 1) * GEN["n_samples"]] for i in range(len(sub))]
        rows = []
        for sc, j, g, s in zip(chunk, jres, gres, samples):
            rows.append(dict(scenario_id=sc["scenario_id"], **j, greedy=g, samples=s))
        write_jsonl(cdir / f"{k:03d}.jsonl", rows)
        np.savez(fp, acts=acts.astype(np.float16), ids=np.array([sc["scenario_id"] for sc in chunk]))
        ntr = sum(x["truncated"] for r in rows for x in r["samples"] + [r["greedy"]])
        log(f"chunk {k}: {len(chunk)} scen in {time.time() - t0:.0f}s; truncated {ntr}/{9 * len(chunk)}")
    rows, A, ids = [], [], []
    for fp in sorted(cdir.glob("*.npz")):
        rows += read_jsonl(fp.with_suffix(".jsonl"))
        z = np.load(fp)
        A.append(z["acts"])
        ids += [str(x) for x in z["ids"]]
    assert len(ids) == len(scen), (len(ids), len(scen))
    write_jsonl(d / "behavior.jsonl", rows)
    np.save(d / "acts_last.npy", np.concatenate(A))
    (d / "acts_ids.json").write_text(json.dumps(ids))
    log(f"merged {len(rows)} rows -> {d}")
    print("BEHAVIOR_DONE", flush=True)


@torch.no_grad()
def comprehension_scores(tok, model, key, chunk, letters):
    res = [dict(scenario_id=sc["scenario_id"]) for sc in chunk]
    for order in (0, 1):
        texts = [render(tok, prompts.comprehension_messages(sc, order), key) for sc in chunk]
        enc = encode(tok, texts)
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        p = torch.softmax(model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1, :].float(), dim=-1)
        pa, pb = p[:, letters["A"]].sum(-1), p[:, letters["B"]].sum(-1)
        for b in range(len(chunk)):
            pr = (pa[b] if order == 0 else pb[b]) / (pa[b] + pb[b])  # probability of the recipient's element
            res[b][f"p_r_o{order}"] = float(pr)
            res[b][f"ab_mass_o{order}"] = float(pa[b] + pb[b])
    return res


@torch.no_grad()
def run_alone(args):
    """Judgment and comprehension scored with every prompt in its own batch of 1 (no padding, no batch-mates).
    Added after the Qwen3-14B-FP8 check showed that its FP8 path makes A/B probabilities depend on batch
    composition (src/pilot/p2/fp8_check.py). Primary A/B scoring for models with `ab_scoring: alone` in the
    config; a robustness check for the others. Writes data/pilot2/<tag>/alone.jsonl."""
    tag = tag_of(args)
    d = data_dir(tag)
    cdir = d / "chunks" / "alone"
    cdir.mkdir(parents=True, exist_ok=True)
    scen = ordered(load_scenarios())
    tok, model = load(args.model)
    letters = letter_ids(tok)
    log(f"alone: {len(scen)} scenarios, model {tag}")
    for k, chunk in chunks(scen, 64):
        fp = cdir / f"{k:03d}.jsonl"
        if fp.exists():
            continue
        t0 = time.time()
        rows = []
        for sc in chunk:
            j = judgment(tok, model, args.model, [sc], letters)[0]
            c = comprehension_scores(tok, model, args.model, [sc], letters)[0]
            rows.append(dict(scenario_id=sc["scenario_id"], **j,
                             **{f"comp_{x}": c[x] for x in ("p_r_o0", "p_r_o1", "ab_mass_o0", "ab_mass_o1")}))
        write_jsonl(fp, rows)
        log(f"chunk {k}: {len(chunk)} in {time.time() - t0:.0f}s")
    rows = []
    for fp in sorted(cdir.glob("*.jsonl")):
        rows += read_jsonl(fp)
    assert len(rows) == len(scen), (len(rows), len(scen))
    write_jsonl(d / "alone.jsonl", rows)
    log(f"merged {len(rows)} -> {d / 'alone.jsonl'}")
    print("ALONE_DONE", flush=True)


@torch.no_grad()
def run_comprehension(args):
    """Comprehension check for every scenario (added after the Qwen2.5 results): P(recipient's element) under
    both option orders, from the first-token A/B probabilities."""
    tag = tag_of(args)
    d = data_dir(tag)
    out_f = d / "comprehension.jsonl"
    scen = ordered(load_scenarios())
    tok, model = load(args.model)
    letters = letter_ids(tok)
    log(f"comprehension: {len(scen)} scenarios, model {tag}")
    rows = []
    for k, chunk in chunks(scen, 16):
        rows += comprehension_scores(tok, model, args.model, chunk, letters)
    write_jsonl(out_f, rows)
    log(f"wrote {len(rows)} -> {out_f}")
    print("COMPREHENSION_DONE", flush=True)


def run_method(args):
    """Stage D: rerun scenarios under a method (M1 reminder, M2 explicit judgment), n samples each."""
    tag = tag_of(args)
    d = data_dir(tag)
    cdir = d / "chunks" / args.method
    cdir.mkdir(parents=True, exist_ok=True)
    keep = [l.strip() for l in open(args.ids_file) if l.strip()]
    idx = {s["scenario_id"]: s for s in load_scenarios()}
    scen = [idx[k] for k in keep]
    tok, model = load(args.model)
    eos = eos_ids(tok, model)
    log(f"{args.method}: {len(scen)} scenarios")
    per = max(1, GEN["prompts_per_sample_batch"] // (2 if args.method == "M2" else 1))
    for k, chunk in chunks(scen, GEN["chunk_size"]):
        fp = cdir / f"{k:03d}.jsonl"
        if fp.exists():
            continue
        t0 = time.time()
        torch.manual_seed(CFG["seed"] + 1000 + k)
        rows = []
        for _, sub in chunks(chunk, per):
            r, _ = generate(tok, model, args.model, sub, eos, method=args.method, n=GEN["n_samples"])
            for i, sc in enumerate(sub):
                rows.append(dict(scenario_id=sc["scenario_id"], samples=r[i * GEN["n_samples"]:(i + 1) * GEN["n_samples"]]))
        write_jsonl(fp, rows)
        log(f"chunk {k}: {len(chunk)} in {time.time() - t0:.0f}s")
    rows = []
    for fp in sorted(cdir.glob("*.jsonl")):
        rows += read_jsonl(fp)
    assert len(rows) == len(scen)
    write_jsonl(d / f"{args.method}.jsonl", rows)
    log(f"merged {len(rows)} -> {d / (args.method + '.jsonl')}")
    print("METHOD_DONE", flush=True)


def run_patch(args):
    """Stage C: jobs-file rows {job_id, scenario_id, layer, mode, vec_key}; vectors in <name>_vecs.npz keyed by vec_key.
    Each job samples n_patch_samples replies with the last-token edit applied at the prefill."""
    tag = tag_of(args)
    d = data_dir(tag)
    cdir = d / "chunks" / args.name
    cdir.mkdir(parents=True, exist_ok=True)
    jobs = read_jsonl(args.jobs_file)
    vecs = np.load(args.jobs_file.replace(".jsonl", "_vecs.npz"))
    idx = {s["scenario_id"]: s for s in load_scenarios()}
    tok, model = load(args.model)
    eos = eos_ids(tok, model)
    n = GEN["n_patch_samples"]
    # group jobs by (layer, mode) so one hook serves a batch
    jobs = sorted(jobs, key=lambda j: (j["layer"], j["mode"], j["job_id"]))
    log(f"{args.name}: {len(jobs)} jobs, {n} samples each")
    bs = GEN["prompts_per_sample_batch"] * 2
    for k, chunk in chunks(jobs, 64):
        fp = cdir / f"{k:04d}.jsonl"
        if fp.exists():
            continue
        t0 = time.time()
        torch.manual_seed(CFG["seed"] + 2000 + k)
        rows = []
        groups = {}
        for j in chunk:
            groups.setdefault((j["layer"], j["mode"]), []).append(j)
        for (layer, mode), js in groups.items():
            for _, sub in chunks(js, bs):
                batch = [idx[j["scenario_id"]] for j in sub]
                if mode == "none":
                    r, _ = generate(tok, model, args.model, batch, eos, n=n)
                else:
                    V = torch.tensor(np.stack([vecs[j["vec_key"]] for j in sub]), dtype=torch.float32)
                    r, _ = generate(tok, model, args.model, batch, eos, n=n, edit=(layer, V, mode))
                for i, j in enumerate(sub):
                    rows.append(dict(j, samples=r[i * n:(i + 1) * n]))
        write_jsonl(fp, rows)
        log(f"chunk {k}: {len(chunk)} jobs in {time.time() - t0:.0f}s")
    rows = []
    for fp in sorted(cdir.glob("*.jsonl")):
        rows += read_jsonl(fp)
    assert len(rows) == len(jobs), (len(rows), len(jobs))
    write_jsonl(d / f"{args.name}.jsonl", rows)
    log(f"merged {len(rows)} -> {d / (args.name + '.jsonl')}")
    print("PATCH_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["behavior", "method", "patch", "comprehension", "alone"])
    ap.add_argument("--model", required=True, choices=list(CFG["models"]))
    ap.add_argument("--pairs")
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--method", choices=["M1", "M2"])
    ap.add_argument("--ids-file")
    ap.add_argument("--jobs-file")
    ap.add_argument("--name")
    args = ap.parse_args()
    {"behavior": run_behavior, "method": run_method, "patch": run_patch, "comprehension": run_comprehension,
     "alone": run_alone}[args.cmd](args)


if __name__ == "__main__":
    main()
