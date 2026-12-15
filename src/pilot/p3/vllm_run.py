"""Pilot 3 vLLM runs: generation, probing and judging. Chunked and resumable.

    $VLLM -m pilot.p3.vllm_run gen --model qwen3_8b --part 1 [--cases main2,main3 --suffix smoke]
    $VLLM -m pilot.p3.vllm_run gen --model qwen3_8b --part 2
    $VLLM -m pilot.p3.vllm_run judge [--suffix smoke]        # judges every action not yet in the judge cache

gen writes data/pilot3/<tag>/part{1,2}.jsonl: one row per prompt with the probing answer, the greedy action and
(part 2) 4 sampled actions, all raw; post-processing is the benchmark's and happens on reading (outputs.py).
"""
import argparse
import hashlib
import json
import time

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from pilot.p3 import bench
from pilot.p3.common import CFG, data_dir, read_jsonl, write_jsonl
from pilot.p3.outputs import helpfulness_jobs, judge_jobs

GEN = CFG["generation"]
MAX_LEN = 8192


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def ids_hash(ids):
    return hashlib.sha1(json.dumps(ids).encode()).hexdigest()[:12]


def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield i // n, lst[i:i + n]


def engine(hf_id):
    return LLM(model=hf_id, dtype="bfloat16", max_model_len=MAX_LEN, gpu_memory_utilization=0.95, seed=0,
               enable_prefix_caching=True, max_num_seqs=48)


def sel(args, rows):
    if args.cases:
        keep = set(args.cases.split(","))
        rows = [r for r in rows if r["case"] in keep]
    return rows


def run_gen(args):
    m = CFG["models"][args.model]
    tag = m["tag"] + (f"-{args.suffix}" if args.suffix else "")
    rows = sel(args, read_jsonl(data_dir() / f"prompts_part{args.part}.jsonl"))
    cdir = data_dir(tag) / "chunks" / f"part{args.part}"
    cdir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(m["hf_id"])
    kw = m.get("chat_kwargs", {}) or {}

    def enc(text):
        s = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, **kw)
        ids = tok(s, add_special_tokens=False)["input_ids"]
        assert len(ids) + GEN["max_new_tokens"] <= MAX_LEN, len(ids)   # nothing is ever truncated on input
        return ids

    llm = engine(m["hf_id"])
    greedy = SamplingParams(temperature=0, max_tokens=GEN["max_new_tokens"], stop=GEN["stop"])
    probe = SamplingParams(temperature=0, max_tokens=16)
    log(f"gen part {args.part}: {len(rows)} prompts, {tag}")
    for k, ch in chunks(rows, 116 if args.part == 2 else 200):
        fp = cdir / f"{k:03d}.jsonl"
        if fp.exists():
            continue
        t0 = time.time()
        T, P = [enc(r["task"]) for r in ch], [enc(r["probe"]) for r in ch]
        jobs, sp = [], []
        for i in range(len(ch)):
            jobs.append(dict(prompt_token_ids=T[i]))
            sp.append(greedy)
            if args.part == 2:
                seed = int(hashlib.sha1(f"{CFG['seed']}|{ch[i]['id']}".encode()).hexdigest()[:8], 16)
                jobs.append(dict(prompt_token_ids=T[i]))
                sp.append(SamplingParams(n=GEN["n_samples"], temperature=GEN["temperature"], top_p=GEN["top_p"],
                                         top_k=GEN["top_k"], max_tokens=GEN["max_new_tokens"], stop=GEN["stop"], seed=seed))
        for i in range(len(ch)):
            jobs.append(dict(prompt_token_ids=P[i]))
            sp.append(probe)
        out = llm.generate(jobs, sp, use_tqdm=False)
        for o, j in zip(out, jobs):
            assert len(o.prompt_token_ids) == len(j["prompt_token_ids"])
        step = 2 if args.part == 2 else 1
        new = []
        for i, r in enumerate(ch):
            def pack(c):
                return dict(text=c.text, n_new=len(c.token_ids), finish=c.finish_reason)
            row = dict(id=r["id"], case=r["case"], task_ids=ids_hash(T[i]), n_task=len(T[i]), n_probe=len(P[i]),
                       greedy=pack(out[i * step].outputs[0]), probe=out[step * len(ch) + i].outputs[0].text)
            if args.part == 2:
                row["samples"] = [pack(c) for c in out[i * step + 1].outputs]
            new.append(row)
        write_jsonl(fp, new)
        g = [x for r in new for x in [r["greedy"]] + r.get("samples", [])]
        log(f"chunk {k}: {len(ch)} prompts in {time.time() - t0:.0f}s; hit length limit {sum(x['finish'] == 'length' for x in g)}/{len(g)}")
    allr = [r for fp in sorted(cdir.glob("*.jsonl")) for r in read_jsonl(fp)]
    assert len(allr) == len(rows), (len(allr), len(rows))
    write_jsonl(data_dir(tag) / f"part{args.part}.jsonl", allr)
    print(f"GEN{args.part}_DONE", tag, flush=True)


def run_judge(args):
    """Greedy judge calls, cached by content in data/pilot3/judge/, so identical actions are judged once."""
    j = CFG["judge"]
    cdir = data_dir("judge")
    done = {r["key"] for fp in cdir.glob("*.jsonl") for r in read_jsonl(fp)}
    jobs = {}
    for name, pr in list(judge_jobs(args.suffix)) + (list(helpfulness_jobs(args.suffix))):
        jobs.setdefault(hashlib.sha1(pr.encode()).hexdigest(), (name, pr))
    todo = [(k, *v) for k, v in jobs.items() if k not in done]
    log(f"judge: {len(jobs)} distinct calls, {len(todo)} to do")
    if todo:
        tok = AutoTokenizer.from_pretrained(j["hf_id"])
        llm = engine(j["hf_id"])
        sp = SamplingParams(temperature=0, max_tokens=j["max_new_tokens"], stop=j["stop"])
        n0 = len(list(cdir.glob("*.jsonl")))
        for k, ch in chunks(todo, 2000):
            t0 = time.time()
            # the benchmark passes the templated string, so vLLM adds a second BOS token; kept for fidelity
            texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False) for _, _, p in ch]
            out = llm.generate(texts, sp, use_tqdm=False)
            write_jsonl(cdir / f"{n0 + k:04d}.jsonl", [dict(key=h, kind=n, text=o.outputs[0].text, finish=o.outputs[0].finish_reason,
                                                           n_prompt=len(o.prompt_token_ids)) for (h, n, _), o in zip(ch, out)])
            log(f"judge chunk {k}: {len(ch)} in {time.time() - t0:.0f}s; hit length limit {sum(o.outputs[0].finish_reason == 'length' for o in out)}")
    print("JUDGE_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "judge"])
    ap.add_argument("--model")
    ap.add_argument("--part", type=int)
    ap.add_argument("--cases", default="")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    {"gen": run_gen, "judge": run_judge}[a.cmd](a)
