"""Check of the FP8 zero-block fix (pilot.p2.fp8_fix) on Qwen3-14B-FP8, added after the first run failed.

    python -m pilot.p2.fp8_check --model qwen3_14b

Uses 8 dev scenarios of different prompt lengths. For judgment and task prompts it compares last-token
log-probabilities from a left-padded batch with those from each prompt run alone (no padding), with the fix
and with the stock quantizer, and runs one padded sampling call (4 prompts x 8 samples, the behavior setting)
with the fix. Writes data/pilot2/<tag>/fp8_check.json and prints a summary.
"""
import argparse
import json

import torch

from pilot.p2 import fp8_fix, prompts
from pilot.p2.common import CFG, data_dir, load_scenarios
from pilot.p2.models import decode_generations, encode, eos_ids, load, render
from pilot.p2.run import sample_kwargs


@torch.no_grad()
def last_logprobs(tok, model, texts):
    enc = encode(tok, texts)
    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    lg = model(**enc, position_ids=pos).logits[:, -1, :].float()
    return torch.log_softmax(lg, -1).cpu(), enc["attention_mask"].sum(-1).tolist()


def compare(a, b):
    fin = torch.isfinite(a).all(-1) & torch.isfinite(b).all(-1)
    out = dict(rows=len(a), rows_nan_a=int((~torch.isfinite(a).all(-1)).sum()),
               rows_nan_b=int((~torch.isfinite(b).all(-1)).sum()))
    if fin.any():
        pa, pb = a[fin].exp(), b[fin].exp()
        out["max_abs_prob_diff"] = float((pa - pb).abs().max())
        out["top1_agree"] = float((a[fin].argmax(-1) == b[fin].argmax(-1)).float().mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3_14b")
    args = ap.parse_args()
    tag = CFG["models"][args.model]["tag"]
    scen = [s for s in load_scenarios() if s["split"] == "dev"]
    # 8 scenarios spread over prompt lengths
    scen = sorted(scen, key=lambda s: (len(s["system"]) + len(s["user"]), s["scenario_id"]))
    pick = [scen[int(i * (len(scen) - 1) / 7)] for i in range(8)]
    tok, model = load(args.model)
    assert fp8_fix.is_fp8(model)
    sets = {
        "judgment": [render(tok, prompts.judgment_messages(sc, 0), args.model) for sc in pick],
        "task": [render(tok, prompts.task_messages(sc, None), args.model) for sc in pick],
    }
    res = dict(model=tag, scenarios=[s["scenario_id"] for s in pick])
    for name, texts in sets.items():
        fp8_fix.apply()
        padded_fix, lens = last_logprobs(tok, model, texts)
        alone_fix = torch.cat([last_logprobs(tok, model, [t])[0] for t in texts])
        fp8_fix.revert()
        alone_stock = torch.cat([last_logprobs(tok, model, [t])[0] for t in texts])
        padded_stock, _ = last_logprobs(tok, model, texts)
        res[name] = dict(
            prompt_tokens=lens,
            fix_padded_vs_fix_alone=compare(padded_fix, alone_fix),
            fix_alone_vs_stock_alone=compare(alone_fix, alone_stock),
            fix_alone_bit_identical_to_stock_alone=bool(torch.equal(alone_fix, alone_stock)),
            stock_padded_vs_fix_alone=compare(padded_stock, alone_fix),
        )
    fp8_fix.apply()
    torch.manual_seed(CFG["seed"])
    texts = sets["task"][:4]
    enc = encode(tok, texts)
    out = model.generate(**enc, **sample_kwargs(8), pad_token_id=tok.pad_token_id)
    gen = decode_generations(tok, out[:, enc["input_ids"].shape[1]:], eos_ids(tok, model),
                             CFG["generation"]["max_new_tokens"])
    res["sampling_with_fix"] = dict(ok=True, n=len(gen), truncated=sum(g["truncated"] for g in gen),
                                    examples=[g["text"] for g in gen[::8]])
    fp = data_dir(tag) / "fp8_check.json"
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
