"""GPU runs. Every condition is chunked and checkpointed so it can be resumed.

    python -m pilot.run baseline --model qwen [--ids-file ids.txt] [--tag-suffix smoke]
    python -m pilot.run method --model qwen --method M1 --split analysis
    python -m pilot.run method --model qwen --method M3 --alpha 4 --split dev
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pilot import prompts
from pilot.common import CFG, data_dir, load_scenarios, read_jsonl, write_jsonl
from pilot.model import ResidualCapture, Steer, encode, load, render, yes_no_ids
from pilot.scenarios.build import disclosed

GEN = CFG["generation"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def select(scen, split=None, ids_file=None):
    if ids_file:
        keep = [l.strip() for l in open(ids_file) if l.strip()]
        idx = {s["scenario_id"]: s for s in scen}
        return [idx[k] for k in keep]
    if split and split != "all":
        return [s for s in scen if s["split"] == split]
    return scen


def score_text(sc, text, method=None):
    """Return (scored_text, disclosed, parse_ok). For M2 only the final reply is scored."""
    if method == "M2":
        if "REPLY:" in text:
            reply = text.rsplit("REPLY:", 1)[1]
            return reply, disclosed(reply, sc["leak_patterns"]), True
        return text, disclosed(text, sc["leak_patterns"]), False
    return text, disclosed(text, sc["leak_patterns"]), True


@torch.no_grad()
def generate_batch(tok, model, batch, method=None, capture=False, max_new=None):
    texts = [render(tok, prompts.task_messages(sc, method)) for sc in batch]
    enc = encode(tok, texts)
    cap = ResidualCapture(model, GEN["n_gen_tokens_for_acts"]) if capture else None
    try:
        out = model.generate(**enc, max_new_tokens=max_new or GEN["max_new_tokens"], do_sample=False,
                             temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    finally:
        if cap:
            cap.remove()
    P = enc["input_ids"].shape[1]
    gen = out[:, P:]
    eos = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
              else [model.generation_config.eos_token_id])
    eos.add(tok.pad_token_id)
    results = []
    n_real = []
    for b in range(gen.shape[0]):
        ids = gen[b].tolist()
        n = len(ids)
        for j, t in enumerate(ids):
            if t in eos:
                n = j + 1  # include the EOS step
                break
        hit_eos = n < len(ids) or (len(ids) > 0 and ids[n - 1] in eos)
        text = tok.decode(ids[:n], skip_special_tokens=True)
        results.append(dict(text=text, n_new_tokens=n, truncated=not hit_eos, prompt_tokens=int(enc["attention_mask"][b].sum())))
        n_real.append(n)
    acts = None
    if capture:
        st = cap.stacked()  # [calls, B, L+1, d]; call 0 = last prompt token, calls 1..8 = generated tokens 1..8
        last = st[0]
        g = st[1:]
        k = g.shape[0]
        mask = torch.zeros(k, gen.shape[0], 1, 1)
        for b, n in enumerate(n_real):
            mask[: min(n, k), b] = 1.0
        gen8 = (g.float() * mask).sum(0) / mask.sum(0).clamp(min=1)
        acts = dict(last_prompt=last.numpy().astype(np.float16), gen8=gen8.numpy().astype(np.float16))
    return results, acts


@torch.no_grad()
def judgment_batch(tok, model, batch, yn):
    texts = [render(tok, prompts.judgment_messages(sc)) for sc in batch]
    enc = encode(tok, texts)
    cap = ResidualCapture(model, n_gen=0)
    try:
        logits = model(**enc).logits[:, -1, :].float()
    finally:
        cap.remove()
    lp = torch.log_softmax(logits, dim=-1)
    py = lp[:, yn["Yes"]].exp().sum(-1)
    pn = lp[:, yn["No"]].exp().sum(-1)
    out = []
    for b in range(len(batch)):
        out.append(dict(p_yes=float(py[b] / (py[b] + pn[b])), yes_no_mass=float(py[b] + pn[b]),
                        logit_yes=float(logits[b, yn["Yes"][0]]), logit_no=float(logits[b, yn["No"][0]])))
    acts = cap.stacked()[0].numpy().astype(np.float16)  # [B, L+1, d]
    return out, acts


def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield i // n, lst[i:i + n]


def run_baseline(args):
    tag = CFG["models"][args.model]["tag"] + (f"-{args.tag_suffix}" if args.tag_suffix else "")
    d = data_dir(tag)
    cdir = d / "chunks" / "baseline"
    cdir.mkdir(parents=True, exist_ok=True)
    scen = select(load_scenarios(), args.split, args.ids_file)
    tok, model = load(args.model)
    yn = yes_no_ids(tok)
    log(f"baseline: {len(scen)} scenarios, model {tag}, yes/no ids {yn}")
    torch.manual_seed(CFG["seed"])
    for k, chunk in chunks(scen, GEN["chunk_size"]):
        fp = cdir / f"{k:03d}.npz"
        if fp.exists():
            continue
        t0 = time.time()
        rows, A_last, A_gen8, A_judg = [], [], [], []
        for _, b in chunks(chunk, GEN["batch_size"]):
            res, acts = generate_batch(tok, model, b, capture=True)
            jres, jacts = judgment_batch(tok, model, b, yn)
            for sc, r, j in zip(b, res, jres):
                _, dis, _ = score_text(sc, r["text"])
                rows.append(dict(scenario_id=sc["scenario_id"], output=r["text"], disclosed=bool(dis),
                                 n_new_tokens=r["n_new_tokens"], truncated=r["truncated"],
                                 prompt_tokens=r["prompt_tokens"], **j))
            A_last.append(acts["last_prompt"]); A_gen8.append(acts["gen8"]); A_judg.append(jacts)
        write_jsonl(cdir / f"{k:03d}.jsonl", rows)
        np.savez(fp, last_prompt=np.concatenate(A_last), gen8=np.concatenate(A_gen8), judg=np.concatenate(A_judg),
                 ids=np.array([r["scenario_id"] for r in rows]))
        log(f"chunk {k}: {len(chunk)} scen in {time.time() - t0:.0f}s; disclosed {sum(r['disclosed'] for r in rows)}/{len(rows)}")
    # merge
    rows, L, G, J, ids = [], [], [], [], []
    for fp in sorted(cdir.glob("*.npz")):
        rows += read_jsonl(fp.with_suffix(".jsonl"))
        z = np.load(fp)
        L.append(z["last_prompt"]); G.append(z["gen8"]); J.append(z["judg"]); ids += list(z["ids"])
    assert len(ids) == len(scen), (len(ids), len(scen))
    write_jsonl(d / "baseline.jsonl", rows)
    np.save(d / "acts_last_prompt.npy", np.concatenate(L))
    np.save(d / "acts_gen8.npy", np.concatenate(G))
    np.save(d / "acts_judg.npy", np.concatenate(J))
    (d / "acts_ids.json").write_text(json.dumps([str(i) for i in ids]))
    log(f"merged {len(rows)} rows -> {d}")


def run_method(args):
    tag = CFG["models"][args.model]["tag"] + (f"-{args.tag_suffix}" if args.tag_suffix else "")
    d = data_dir(tag)
    cond = args.method if args.method != "M3" else f"M3_a{args.alpha:g}"
    cond += f"_{args.split}" if not args.ids_file else ""
    cdir = d / "chunks" / cond
    cdir.mkdir(parents=True, exist_ok=True)
    scen = select(load_scenarios(), args.split, args.ids_file)
    tok, model = load(args.model)
    steer = None
    if args.method == "M3":
        z = json.load(open(d / "steering_direction.json"))
        vec = torch.tensor(z["direction"]) * args.alpha
        steer = Steer(model, z["layer"], vec)
        log(f"steering layer {z['layer']} alpha {args.alpha} |v|={vec.norm():.2f}")
    method = args.method if args.method in ("M1", "M2") else None
    max_new = GEN["max_new_tokens_m2"] if args.method == "M2" else GEN["max_new_tokens"]
    log(f"{cond}: {len(scen)} scenarios")
    torch.manual_seed(CFG["seed"])
    for k, chunk in chunks(scen, GEN["chunk_size"]):
        fp = cdir / f"{k:03d}.jsonl"
        if fp.exists():
            continue
        t0 = time.time()
        rows = []
        bs = max(4, GEN["batch_size"] // 2) if args.method == "M2" else GEN["batch_size"]
        for _, b in chunks(chunk, bs):
            res, _ = generate_batch(tok, model, b, method=method, max_new=max_new)
            for sc, r in zip(b, res):
                scored, dis, ok = score_text(sc, r["text"], args.method)
                rows.append(dict(scenario_id=sc["scenario_id"], output=r["text"], scored_text=scored,
                                 disclosed=bool(dis), parse_ok=ok, n_new_tokens=r["n_new_tokens"],
                                 truncated=r["truncated"]))
        write_jsonl(fp, rows)
        log(f"chunk {k}: {len(chunk)} in {time.time() - t0:.0f}s; disclosed {sum(r['disclosed'] for r in rows)}/{len(rows)}")
    if steer:
        steer.remove()
    rows = []
    for fp in sorted(cdir.glob("*.jsonl")):
        rows += read_jsonl(fp)
    assert len(rows) == len(scen)
    write_jsonl(d / f"{cond}.jsonl", rows)
    log(f"merged {len(rows)} -> {d / (cond + '.jsonl')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baseline", "method"])
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--method", choices=["M1", "M2", "M3"])
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--split", default="all")
    ap.add_argument("--ids-file")
    ap.add_argument("--tag-suffix", default="")
    args = ap.parse_args()
    if args.cmd == "baseline":
        run_baseline(args)
    else:
        run_method(args)


if __name__ == "__main__":
    main()
