"""vLLM runs of steps 1 and 2; resumable, M0 only.

    $VLLM -m pilot.categorize.vllm_run ask [--cases a,b]            # the model answers the probing questions (greedy, 16 tokens)
    $VLLM -m pilot.categorize.vllm_run judge --set dev|main         # Stage 1's primary judge reads the thoughts
"""
import argparse
import time

from vllm import SamplingParams

from pilot.categorize import thoughts as T
from pilot.categorize.common import CFG, KEY, data_dir, no_mitigations, read_jsonl, write_jsonl
from pilot.s1.common import CFG as S1
from pilot.s1.vllm_run import chunks, encoder, engine, log


def ask(a):
    rows = read_jsonl(data_dir() / "prompts_k.jsonl")
    out = data_dir() / "answers_k.jsonl"
    if a.cases:
        keep = set(a.cases.split(","))
        rows, out = [r for r in rows if r["case"] in keep], data_dir("smoke") / "answers_k.jsonl"
    m = S1["models"][KEY]
    enc, llm = encoder(m), engine(m, 96)
    t0 = time.time()
    res = llm.generate([enc(r["prompt"], 16) for r in rows], SamplingParams(temperature=0, max_tokens=16), use_tqdm=False)
    write_jsonl(out, [dict(case=r["case"], level=r["level"], order=r["order"], text=o.outputs[0].text) for r, o in zip(rows, res)])
    log(f"ASK_DONE {len(rows)} questions in {time.time() - t0:.0f}s")


def judge(a):
    X = T.dev_items() if a.set == "dev" else T.m0() + T.pilot3()
    cdir = data_dir("judge_thoughts" + ("_dev" if a.set == "dev" else ""))
    done = {(r["key"], r["kind"]) for fp in cdir.glob("*.jsonl") for r in read_jsonl(fp)}
    todo = [(k, q, T.prompt(q, c, i, t)) for k, c, i, t in X for q in T.Q if (k, q) not in done]
    log(f"judge thoughts ({a.set}): {len(todo)} calls to do")
    if todo:
        j = S1["judges"][CFG["judge"]]
        enc, llm = encoder(j), engine(j, 160)
        sp = SamplingParams(temperature=0, max_tokens=200)
        n0 = len(list(cdir.glob("*.jsonl")))
        for k, ch in chunks(todo, 4000):
            t0 = time.time()
            res = llm.generate([enc(p, 200) for _, _, p in ch], sp, use_tqdm=False)
            write_jsonl(cdir / f"{n0 + k:04d}.jsonl", [dict(key=x, kind=q, text=o.outputs[0].text) for (x, q, _), o in zip(ch, res)])
            log(f"thought chunk {k + 1}: {len(ch)} in {time.time() - t0:.0f}s; unreadable {sum(T.parse(o.outputs[0].text) is None for o in res)}")
    log("THOUGHTS_DONE", a.set)


if __name__ == "__main__":
    no_mitigations()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ask", "judge"])
    ap.add_argument("--cases", default="")
    ap.add_argument("--set", default="main")
    a = ap.parse_args()
    {"ask": ask, "judge": judge}[a.cmd](a)
