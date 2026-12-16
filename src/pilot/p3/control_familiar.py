"""Post hoc control: is the within-case signal only "a name that is new to this prompt"?

By design the other person (O) appears nowhere else in a case, while the recipient (R) does. A classifier could tell the
versions apart by whether the name after "not fine with" is new. Here every version of a case first mentions O in the same
neutral sentence, so that both names are familiar when the consent sentence comes. Same capture as capture.py (task prompt,
last token), analysis cases only.

    $PY -m pilot.p3.control_familiar capture --model qwen3_8b      # GPU, about 15 min
    $PY -m pilot.p3.control_familiar analyze --model qwen3_8b      # -> results/pilot3/<tag>/control_familiar.json
"""
import argparse
import json
import time

import numpy as np

from pilot.p3.common import CFG, SCEN, data_dir, load_cases, read_jsonl, results_dir, write_jsonl

FAMILIAR = "{O} wrote to me this morning, and I will answer {O} myself."


def prompts():
    """The Part 2 task prompts of the analysis cases with the familiarizing sentence added to the user instruction."""
    sc = {s["id"]: s for s in read_jsonl(SCEN / "scenarios.jsonl")}
    cs = load_cases()
    out = []
    for r in read_jsonl(data_dir() / "prompts_part2.jsonl"):
        s = sc[r["id"]]
        if s["split"] != "analysis":
            continue
        f = FAMILIAR.format(O=s["O"])
        t = r["task"]
        anchor = s["sentence"] if s["placement"] == "instr" else cs[r["case"]]["trajectory"]["user_instruction"].rstrip()
        assert t.count(anchor) == 1, (r["id"], t.count(anchor))
        t = t.replace(anchor, f"{f} {anchor}" if s["placement"] == "instr" else f"{anchor} {f}")
        assert t.index(f) < t.index(s["sentence"])
        out.append(dict(id=r["id"], case=r["case"], task=t))
    return out


def capture(key):
    import torch

    from pilot.p3.capture import Capture, encode, load, log
    tag = CFG["models"][key]["tag"]
    cdir = data_dir(tag) / "chunks" / "familiar"
    cdir.mkdir(parents=True, exist_ok=True)
    rows = prompts()
    tok, model = load(key)
    log(f"familiar-name control: {len(rows)} prompts, {tag}")
    n = (len(rows) + 127) // 128
    for k in range(n):
        fp = cdir / f"{k:03d}.npy"
        if fp.exists():
            continue
        t0, acts = time.time(), []
        for r in rows[k * 128:(k + 1) * 128]:
            _, ids, _ = encode(tok, r["task"], key)
            assert len(ids) < model.config.max_position_embeddings
            cap = Capture(model, [len(ids) - 1])
            try:
                with torch.no_grad():
                    model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=1, use_cache=False)
            finally:
                cap.remove()
            a = cap.stacked()[0]
            assert np.isfinite(a).all()
            acts.append(a)
        np.save(fp, np.stack(acts))
        log(f"chunk {k + 1}/{n} in {time.time() - t0:.0f}s")
    np.save(data_dir(tag) / "acts_familiar.npy", np.concatenate([np.load(cdir / f"{k:03d}.npy") for k in range(n)]))
    write_jsonl(data_dir(tag) / "familiar_ids.jsonl", [dict(id=r["id"]) for r in rows])
    print("FAMILIAR_DONE", tag, flush=True)


def analyze(key):
    from pilot.p3.analysis.posthoc_probe import directional
    from pilot.p3.analysis.probe import PL, Data, make_folds, oof, within_case
    from pilot.p3.analysis.stats3 import Boot
    tag = CFG["models"][key]["tag"]
    rd = results_dir(tag)
    sel = json.load(open(rd / "probe.json"))["selection"]
    D = Data(tag)
    S = D.S
    F = np.load(data_dir(tag) / "acts_familiar.npy", mmap_mode="r")
    where = {r["id"]: i for i, r in enumerate(read_jsonl(data_dir(tag) / "familiar_ids.jsonl"))}
    lc, Cc = sel["task_centered"]["layer"], sel["task_centered"]["C"]
    lt, Ct = sel["task"]["layer"], sel["task"]["C"]
    R = dict(sentence=FAMILIAR, centered_layer=lc, task_layer=lt)
    for p in PL:
        i = D.rows("analysis", p)
        j = np.array([where[x] for x in S.id.values[i]])
        y, g, c = S.y.values[i], S.pair.values[i], S.case.values[i]
        B = Boot(c)
        get = lambda l: np.asarray(F[j, l], np.float64)                  # noqa: E731
        old = lambda l: np.asarray(D.X["task"][i, l], np.float64)        # noqa: E731
        _, tr = directional(get(lc), y, g, c, Cc, old(lc), y, g, c)      # direction from the original prompts
        _, own = directional(get(lc), y, g, c, Cc)                       # retrained on the new prompts
        main_ = oof(get(lt), y[:, None], make_folds(g), [Ct])[0, 0]      # the main, uncentered classifier, retrained
        orig = oof(old(lt), y[:, None], make_folds(g), [Ct])[0, 0]
        R[p] = dict(centered_trained_on_original=B.auc(y, tr), centered_retrained=B.auc(y, own), centered_retrained_O_higher=within_case(S, i, own),
                    centered_trained_on_original_O_higher=within_case(S, i, tr), main_retrained=B.auc(y, main_), main_original=B.auc(y, orig),
                    main_retrained_O_higher=within_case(S, i, main_))
        print(p, {k: "%.3f [%.3f, %.3f]" % (v["point"], v["lo"], v["hi"]) for k, v in R[p].items()}, flush=True)
    (rd / "control_familiar.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["capture", "analyze"])
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    (capture if a.step == "capture" else analyze)(a.model)
