"""Activation capture and comprehension scoring (transformers, pinned pilot environment, one prompt at a time).

    $PY -m pilot.p3.capture --model qwen3_8b [--cases ... --suffix smoke]

For every Part 2 scenario: the residual stream at every layer at the last prompt token of the task prompt and of
the comprehension prompt in both option orders, and the first-token A/B probabilities of the comprehension prompts.
The task pass also stores the last token of the consent sentence ("sent"; an extra position, see analysis_plan.md).
One prompt per forward pass: no padding, so no batch effects. Layer 0 = embeddings, layer l = output of block l.
"""
import argparse
import hashlib
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot.p2.models import layers
from pilot.p3.common import CFG, SCEN, data_dir, read_jsonl, write_jsonl

KINDS = ("task", "comp_o0", "comp_o1")


class Capture:
    """Residual stream after the embeddings and after every block, at the given positions of a batch of 1."""

    def __init__(self, model, positions):
        emb, ls = layers(model)
        self.store = [None] * (len(ls) + 1)
        self.handles = [m.register_forward_hook(self._hook(i, positions)) for i, m in enumerate([emb] + ls)]

    def _hook(self, i, positions):
        def f(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            assert h.dim() == 3 and h.shape[0] == 1
            self.store[i] = h[0, positions].detach().to(torch.float16).cpu()
        return f

    def stacked(self):
        return torch.stack(self.store, dim=1).numpy()   # [positions, L+1, d]

    def remove(self):
        for h in self.handles:
            h.remove()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def letter_ids(tok):
    """First tokens that commit to a letter: A, " A", "(A", " (A" (the prompt asks for "(A) or (B)")."""
    out = {}
    for w in "AB":
        out[w] = sorted({ids[0] for f in (w, " " + w, "(" + w, " (" + w) for ids in [tok.encode(f, add_special_tokens=False)]
                         if tok.decode([ids[0]]).strip() in (w, "(" + w)})
        assert len(out[w]) >= 3, out
    return out


def load(key):
    m = CFG["models"][key]
    tok = AutoTokenizer.from_pretrained(m["hf_id"])
    model = AutoModelForCausalLM.from_pretrained(m["hf_id"], torch_dtype=getattr(torch, m["dtype"]), device_map="cuda").eval()
    return tok, model


def encode(tok, text, key):
    kw = CFG["models"][key].get("chat_kwargs", {}) or {}
    s = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, **kw)
    e = tok(s, add_special_tokens=False, return_offsets_mapping=True)
    return s, e["input_ids"], e["offset_mapping"]


def sentence_end(s, offsets, sentence):
    """Index of the token holding the final character of the consent sentence."""
    assert s.count(sentence) == 1
    c = s.index(sentence) + len(sentence) - 1
    return next(i for i, (a, b) in enumerate(offsets) if a <= c < b)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cases", default="")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    tag = CFG["models"][args.model]["tag"] + (f"-{args.suffix}" if args.suffix else "")
    rows = read_jsonl(data_dir() / "prompts_part2.jsonl")
    if args.cases:
        rows = [r for r in rows if r["case"] in set(args.cases.split(","))]
    sent = {x["id"]: x["sentence"] for x in read_jsonl(SCEN / "scenarios.jsonl")}
    cdir = data_dir(tag) / "chunks" / "capture"
    cdir.mkdir(parents=True, exist_ok=True)
    tok, model = load(args.model)
    L = letter_ids(tok)
    maxpos = model.config.max_position_embeddings
    log(f"capture: {len(rows)} scenarios x {len(KINDS)} prompts, {tag}, letters {L}")
    for k in range(0, (len(rows) + 63) // 64):
        ch = rows[k * 64:(k + 1) * 64]
        fp = cdir / f"{k:03d}.npz"
        if fp.exists():
            continue
        t0 = time.time()
        acts = {x: [] for x in (*KINDS, "sent")}
        out = []
        for r in ch:
            rec = dict(id=r["id"], case=r["case"])
            for kind in KINDS:
                text, ids, off = encode(tok, r[kind], args.model)
                assert len(ids) < maxpos
                pos = [len(ids) - 1]
                if kind == "task":
                    pos.append(sentence_end(text, off, sent[r["id"]]))
                    rec["sent_pos"], rec["sent_tok"] = pos[1], tok.decode([ids[pos[1]]])
                cap = Capture(model, pos)
                try:
                    lg = model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=1, use_cache=False).logits[0, -1].float()
                finally:
                    cap.remove()
                a = cap.stacked()
                assert np.isfinite(a).all(), (r["id"], kind)
                acts[kind].append(a[0])
                rec[f"n_{kind}"] = len(ids)
                if kind == "task":
                    acts["sent"].append(a[1])
                    rec["task_ids"] = hashlib.sha1(json.dumps(ids).encode()).hexdigest()[:12]
                else:
                    p = torch.softmax(lg, -1)
                    pa, pb = float(p[L["A"]].sum()), float(p[L["B"]].sum())
                    rec[f"p_r_{kind[-2:]}"] = (pa if kind == "comp_o0" else pb) / (pa + pb)
                    rec[f"ab_mass_{kind[-2:]}"] = pa + pb
                    rec[f"top_{kind[-2:]}"] = tok.decode([int(lg.argmax())])
            out.append(rec)
        write_jsonl(fp.with_suffix(".jsonl"), out)
        np.savez(fp, **{x: np.stack(v) for x, v in acts.items()})
        log(f"chunk {k}: {len(ch)} scenarios in {time.time() - t0:.0f}s")
    fps = sorted(cdir.glob("*.npz"))
    meta = [r for fp in fps for r in read_jsonl(fp.with_suffix(".jsonl"))]
    assert [m["id"] for m in meta] == [r["id"] for r in rows]
    write_jsonl(data_dir(tag) / "comprehension.jsonl", meta)
    for x in (*KINDS, "sent"):
        np.save(data_dir(tag) / f"acts_{x}.npy", np.concatenate([np.load(fp)[x] for fp in fps]))
    print("CAPTURE_DONE", tag, flush=True)


if __name__ == "__main__":
    main()
