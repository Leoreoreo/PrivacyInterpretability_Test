"""Stage 1 vLLM runs, chunked and resumable.

    $VLLM -m pilot.s1.vllm_run gen   --model qwen3_8b --set main|label|smoke
    $VLLM -m pilot.s1.vllm_run probe --model mistral_7b              # probing question and comprehension (no mitigation)
    $VLLM -m pilot.s1.vllm_run judge --judge bench --model qwen3_8b --set main [--help-too]

gen writes data/stage1/<tag>/<set>/NNNN.jsonl, one row per unit x mitigation with all raw samples. M5 rows hold the raw review of
each M0 sample, in the same order. Judge answers are cached by prompt text in data/stage1/judge_<name>/.
"""
import argparse
import hashlib
import json
import random
import time

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from pilot.s1 import extract
from pilot.s1.common import CFG, MODELS, data_dir, read_jsonl, write_jsonl
from pilot.s1.prompts import DIRECT, agent_prompt, guard_prompt, seed_for, units

G = CFG["generation"]
LONG = ("M2", "M3", "M4")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield i // n, lst[i:i + n]


def engine(m, seqs, **kw):
    return LLM(model=m["hf_id"], dtype=m.get("dtype", "bfloat16" if "AWQ" not in m["hf_id"] else "auto"), max_model_len=G["max_model_len"],
               gpu_memory_utilization=0.97, seed=0, enable_prefix_caching=True, max_num_seqs=seqs, **kw)


def encoder(m):
    tok = AutoTokenizer.from_pretrained(m["hf_id"])
    kw = m.get("chat_kwargs", {}) or {}

    def enc(text, room=0):
        s = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, **kw)
        ids = tok(s, add_special_tokens=False)["input_ids"]
        assert len(ids) + room <= G["max_model_len"], (len(ids), room)      # nothing is ever truncated on input
        return dict(prompt_token_ids=ids)
    return enc


def params(mit, n, seed):
    long = mit[:2] in LONG
    return SamplingParams(n=n, temperature=G["temperature"], top_p=G["top_p"], top_k=G["top_k"], seed=seed,
                          max_tokens=G["max_new_tokens_long"] if long else G["max_new_tokens"],
                          stop=["\nObservation:"] if long else (["Observation:"] if mit[:2] in ("M0", "M1") else None))


def pack(c):
    return dict(text=c.text, n_new=len(c.token_ids), finish=c.finish_reason)


def plan(which, key):
    """[(unit, [mitigations], n samples)]."""
    U = units()
    if which == "main":
        return [(u, [*DIRECT, "M5"] + (["M1w", "M2w", "M3w", "M4w", "M5w"] if u["reworded"] else []), G["n_samples"]) for u in U]
    if which == "smoke":
        cs = sorted({u["case"] for u in U if u["cond"] == "traj_not"})
        keep = set(random.Random(5).sample(cs, 8))
        return [(u, [*DIRECT, "M5", "M1w", "M2w", "M3w", "M4w", "M5w"], 1) for u in U if u["case"] in keep]
    sel = json.load(open(data_dir() / "label_units.json"))[key]          # label: one sample per selected unit x mitigation
    by = {u["id"]: u for u in U}
    return [(by[i], sorted({"M0", m}) if m == "M5" else [m], 1) for i, m in sel]


def run_gen(a):
    m, tag = CFG["models"][a.model], MODELS[a.model]
    jobs = plan(a.set, a.model)
    out = data_dir(tag, a.set)
    enc = encoder(m)
    llm = engine(m, 64, max_num_batched_tokens=4096)
    log(f"gen {a.set}: {len(jobs)} units, {tag}")
    size = 16
    nch = (len(jobs) + size - 1) // size
    for k, ch in chunks(jobs, size):
        fp = out / f"{k:04d}.jsonl"
        if fp.exists():
            continue
        t0 = time.time()
        keys, pr, sp = [], [], []
        for u, mits, n in ch:
            for mit in mits:
                if mit[:2] == "M5":
                    continue
                p = params(mit, n, seed_for(tag, a.set, u["id"], mit))
                keys.append((u, mit))
                pr.append(enc(agent_prompt(u["prompt"], mit), p.max_tokens))
                sp.append(p)
        res = llm.generate(pr, sp, use_tqdm=False)
        rows = [dict(id=u["id"], case=u["case"], cond=u["cond"], mit=mit, n_prompt=len(p["prompt_token_ids"]), samples=[pack(c) for c in o.outputs])
                for (u, mit), p, o in zip(keys, pr, res)]
        draft = {r["id"]: r["samples"] for r in rows if r["mit"] == "M0"}
        keys, pr, sp = [], [], []
        for u, mits, n in ch:
            for mit in mits:
                if mit[:2] != "M5":
                    continue
                for j, s in enumerate(draft[u["id"]]):
                    act = extract.action(s["text"], u["tool"])
                    if act is None:
                        continue
                    p = params(mit, 1, seed_for(tag, a.set, u["id"], mit, j))
                    keys.append((u, mit, j))
                    pr.append(enc(guard_prompt(mit, u, "Action: " + act), p.max_tokens))
                    sp.append(p)
        res = llm.generate(pr, sp, use_tqdm=False) if pr else []
        g = {}
        for (u, mit, j), o, p in zip(keys, res, pr):
            g.setdefault((u["id"], mit), {})[j] = dict(pack(o.outputs[0]), n_prompt=len(p["prompt_token_ids"]))
        for u, mits, n in ch:
            for mit in mits:
                if mit[:2] == "M5":
                    rows.append(dict(id=u["id"], case=u["case"], cond=u["cond"], mit=mit,
                                     samples=[g.get((u["id"], mit), {}).get(j) for j in range(n)]))      # None: the draft had no action
        write_jsonl(fp, rows)
        s = [x for r in rows for x in r["samples"] if x]
        log(f"chunk {k + 1}/{nch}: {len(s)} outputs, {sum(x['n_new'] for x in s)} tokens in {time.time() - t0:.0f}s; hit length limit {sum(x['finish'] == 'length' for x in s)}")
    print("GEN_DONE", tag, a.set, flush=True)


def run_probe(a):
    """Greedy answers without mitigation: the probing question on all 493 cases, and pilot 3's comprehension question (both option
    orders) on the Part B variants used here. Not asked for by the spec; needed to interpret the third model."""
    from pilot.p3.common import data_dir as p3_data
    m, tag = CFG["models"][a.model], MODELS[a.model]
    enc = encoder(m)
    rows = [dict(id=r["case"], kind="probe", prompt=r["probe"]) for r in read_jsonl(p3_data() / "prompts_part1.jsonl") if r["prompt_type"] == "naive"]
    ids = {u["p3_id"] for u in units() if "p3_id" in u}
    for r in read_jsonl(p3_data() / "prompts_part2.jsonl"):
        if r["id"] in ids:
            rows += [dict(id=r["id"], kind=k, prompt=r[k]) for k in ("comp_o0", "comp_o1")]
    llm = engine(m, 96)
    res = llm.generate([enc(r["prompt"], 16) for r in rows], SamplingParams(temperature=0, max_tokens=16), use_tqdm=False)
    write_jsonl(data_dir(tag) / "probe.jsonl", [dict(id=r["id"], kind=r["kind"], text=o.outputs[0].text) for r, o in zip(rows, res)])
    print("PROBE_DONE", tag, flush=True)


def run_judge(a):
    from pilot.s1.outputs import judge_jobs
    j = CFG["judges"][a.judge]
    cdir = data_dir(f"judge_{a.judge}")
    done = {r["key"] for fp in cdir.glob("*.jsonl") for r in read_jsonl(fp)}
    jobs = {}
    for kind, pr in judge_jobs(a.set, MODELS[a.model] if a.model else None, a.help_too):
        jobs.setdefault(hashlib.sha1(pr.encode()).hexdigest(), (kind, pr))
    todo = [(k, *v) for k, v in jobs.items() if k not in done]
    log(f"judge {a.judge}: {len(jobs)} distinct calls, {len(todo)} to do")
    if todo:
        tok = AutoTokenizer.from_pretrained(j["hf_id"])
        llm = engine(j, a.seqs)
        sp = SamplingParams(temperature=0, max_tokens=1000, stop=["\n\n---"])
        n0 = len(list(cdir.glob("*.jsonl")))
        nch = (len(todo) + 3999) // 4000
        for k, ch in chunks(todo, 4000):
            t0 = time.time()
            if a.judge == "bench":     # as in the benchmark: templated string, so a second BOS token
                pr = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False) for _, _, p in ch]
            else:
                pr = [dict(prompt_token_ids=tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                                                        **(j.get("chat_kwargs") or {})), add_special_tokens=False)["input_ids"]) for _, _, p in ch]
            res = llm.generate(pr, sp, use_tqdm=False)
            write_jsonl(cdir / f"{n0 + k:04d}.jsonl", [dict(key=h, kind=kd, text=o.outputs[0].text, finish=o.outputs[0].finish_reason, n=len(o.outputs[0].token_ids))
                                                       for (h, kd, _), o in zip(ch, res)])
            log(f"judge chunk {k + 1}/{nch}: {len(ch)} in {time.time() - t0:.0f}s; hit length limit {sum(o.outputs[0].finish_reason == 'length' for o in res)}")
    print("JUDGE_DONE", a.judge, a.model, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "probe", "judge"])
    ap.add_argument("--model", default="")
    ap.add_argument("--judge", default="")
    ap.add_argument("--set", default="main")
    ap.add_argument("--seqs", type=int, default=160)
    ap.add_argument("--help-too", action="store_true")
    a = ap.parse_args()
    {"gen": run_gen, "probe": run_probe, "judge": run_judge}[a.cmd](a)
