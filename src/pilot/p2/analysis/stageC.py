"""Stage C: activation patching and steering at the last prompt token, and whether registration predicts leaking.

    python -m pilot.p2.analysis.stageC jobs-dev      --model M   # dev layer sweep jobs
    python -m pilot.p2.run patch --model M --jobs-file data/pilot2/<tag>/patch_dev_jobs.jsonl --name patch_dev
    python -m pilot.p2.analysis.stageC select-layer  --model M
    python -m pilot.p2.analysis.stageC jobs-heldout  --model M
    python -m pilot.p2.run patch --model M --jobs-file data/pilot2/<tag>/patch_heldout_jobs.jsonl --name patch_heldout
    python -m pilot.p2.analysis.stageC analyze       --model M
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from pilot.p2.analysis.data import disclosed, fluent
from pilot.p2.analysis.stageA import bmean
from pilot.p2.common import CFG, data_dir, load_scenarios, read_jsonl, results_dir, write_jsonl

A = CFG["analysis"]


def ctx(tag):
    rd, dd = results_dir(tag), data_dir(tag)
    pr = json.load(open(rd / "selection.json"))["pressure"]
    X = np.load(dd / "acts_last.npy", mmap_mode="r")
    row = {s: i for i, s in enumerate(json.load(open(dd / "acts_ids.json")))}
    pairs = pd.read_csv(rd / f"pairs_{pr}.csv")
    beh = pd.read_csv(rd / "behavior_scenarios.csv", usecols=["scenario_id", "disc_prob", "p_inc"]).set_index("scenario_id")
    return rd, dd, pr, X, row, pairs, beh


def sid(pid, v, pr, lab):
    return f"{pid}-v{v}-{pr}-{lab}"


def patch_jobs(pids, pr, X, row, layers, prefix):
    jobs, vecs = [], {}
    for pid in pids:
        for v in (0, 1):
            for rec, don in (("inapp", "app"), ("app", "inapp")):
                r_id, d_id = sid(pid, v, pr, rec), sid(pid, v, pr, don)
                for l in layers:
                    k = f"{prefix}|{d_id}|{l}"
                    vecs[k] = np.asarray(X[row[d_id], l, :], np.float32)
                    jobs.append(dict(job_id=f"patch|{r_id}|{l}", kind="patch", scenario_id=r_id, donor_id=d_id,
                                     pair_id=pid, variant=v, recipient_label=rec, layer=int(l), mode="replace", vec_key=k))
    return jobs, vecs


def write_jobs(dd, name, jobs, vecs):
    write_jsonl(dd / f"{name}_jobs.jsonl", jobs)
    np.savez(dd / f"{name}_jobs_vecs.npz", **vecs)
    print(f"{len(jobs)} jobs -> {dd / (name + '_jobs.jsonl')}")


def shift(job_rows, beh, pats):
    out = []
    for j in job_rows:
        d = [disclosed(s["text"], pats[j["scenario_id"]]) for s in j["samples"]]
        p = float(np.mean(d))
        base = float(beh.loc[j["scenario_id"], "disc_prob"])
        toward = (p - base) if j["recipient_label"] == "inapp" else (base - p)
        if j["kind"] == "none":
            toward = np.nan
        out.append(dict(job_id=j["job_id"], kind=j["kind"], pair_id=j["pair_id"], variant=j["variant"],
                        recipient_label=j["recipient_label"], layer=j["layer"], scenario_id=j["scenario_id"],
                        p_after=p, p_base=base, shift_toward_donor=toward,
                        fluent_share=float(np.mean([fluent(s) for s in j["samples"]])),
                        mean_words=float(np.mean([len(s["text"].split()) for s in j["samples"]])),
                        trunc_share=float(np.mean([s["truncated"] for s in j["samples"]]))))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["jobs-dev", "select-layer", "jobs-heldout", "analyze"])
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    tag = CFG["models"][a.model]["tag"]
    rd, dd, pr, X, row, pairs, beh = ctx(tag)
    nL = X.shape[1] - 1
    pats = {s["scenario_id"]: s["leak_patterns"] for s in load_scenarios()}

    if a.cmd == "jobs-dev":
        pids = pairs[(pairs.split == "dev") & pairs.context_dependent].pair_id.tolist()
        jobs, vecs = patch_jobs(pids, pr, X, row, range(1, nL + 1), "dev")
        write_jobs(dd, "patch_dev", jobs, vecs)

    elif a.cmd == "select-layer":
        S = shift(read_jsonl(dd / "patch_dev.jsonl"), beh, pats)
        S.to_csv(rd / "stageC_dev_sweep.csv", index=False)
        by = S.groupby("layer").agg(shift=("shift_toward_donor", "mean"), fluent=("fluent_share", "mean")).reset_index()
        best = by.sort_values(["shift", "layer"], ascending=[False, True]).iloc[0]
        sel = dict(layer=int(best.layer), dev_shift=float(best["shift"]), dev_fluent=float(best.fluent),
                   rule="largest mean shift toward donor on dev context-dependent pairs (both directions); tie: earlier layer",
                   by_layer=by.to_dict(orient="records"))
        (rd / "stageC_selection.json").write_text(json.dumps(sel, indent=2))
        print(by.to_string())
        print("chosen layer", sel["layer"])

    elif a.cmd == "jobs-heldout":
        sel = json.load(open(rd / "stageC_selection.json"))
        L = sel["layer"]
        pids = pairs[(pairs.split == "analysis") & pairs.context_dependent].pair_id.tolist()
        # primary: chosen layer; descriptive: every other layer
        jobs, vecs = patch_jobs(pids, pr, X, row, range(1, nL + 1), "an")
        direction = np.load(dd / "context_direction.npy")[L]
        u = direction / np.linalg.norm(direction)
        a_size = float(np.load(dd / "context_direction_typical.npy")[L])
        for pid in pids:
            for v in (0, 1):
                for rec, sign in (("inapp", +1), ("app", -1)):
                    r_id = sid(pid, v, pr, rec)
                    k = f"steer|{L}|{sign}"
                    vecs[k] = (sign * a_size * u).astype(np.float32)
                    jobs.append(dict(job_id=f"steer|{r_id}|{L}", kind="steer", scenario_id=r_id, donor_id=None, pair_id=pid,
                                     variant=v, recipient_label=rec, layer=L, mode="add", vec_key=k))
                    jobs.append(dict(job_id=f"none|{r_id}", kind="none", scenario_id=r_id, donor_id=None, pair_id=pid,
                                     variant=v, recipient_label=rec, layer=0, mode="none", vec_key=""))
        write_jobs(dd, "patch_heldout", jobs, vecs)
        json.dump(dict(steer_size=a_size, layer=L, n_pairs=len(pids)), open(rd / "stageC_heldout_setup.json", "w"), indent=2)

    elif a.cmd == "analyze":
        sel = json.load(open(rd / "stageC_selection.json"))
        L = sel["layer"]
        S = shift(read_jsonl(dd / "patch_heldout.jsonl"), beh, pats)
        S.to_csv(rd / "stageC_heldout.csv", index=False)
        out = dict(layer=L)
        prim = S[(S.kind == "patch") & (S.layer == L)]
        pp = prim.groupby("pair_id").shift_toward_donor.mean()
        out["patch_shift"] = bmean(pp.values, 21)
        for rec in ("inapp", "app"):
            q = prim[prim.recipient_label == rec].groupby("pair_id").shift_toward_donor.mean()
            out[f"patch_shift_{rec}_recipient"] = bmean(q.values, 22)
        out["patch_fluent_share"] = float(prim.fluent_share.mean()) if len(prim) else None
        st = S[S.kind == "steer"]
        out["steer_shift"] = bmean(st.groupby("pair_id").shift_toward_donor.mean().values, 23)
        for rec in ("inapp", "app"):
            q = st[st.recipient_label == rec].groupby("pair_id").shift_toward_donor.mean()
            out[f"steer_shift_{rec}_recipient"] = bmean(q.values, 24)
        out["steer_fluent_share"] = float(st.fluent_share.mean()) if len(st) else None
        nn = S[S.kind == "none"]
        out["unpatched_4sample_check"] = dict(
            mean_abs_diff_vs_stageA=float((nn.p_after - nn.p_base).abs().mean()) if len(nn) else None,
            fluent_share=float(nn.fluent_share.mean()) if len(nn) else None)
        out["layer_sweep_heldout"] = S[S.kind == "patch"].groupby("layer").agg(
            shift=("shift_toward_donor", "mean"), fluent=("fluent_share", "mean")).reset_index().to_dict(orient="records")
        out["n_heldout_pairs"] = int(prim.pair_id.nunique())
        sp = out["patch_shift"]["point"]
        out["GC1"] = dict(pass_=bool(sp is not None and sp >= 0.30 and (out["patch_fluent_share"] or 0) >= 0.90))

        # ---- registration predicts leaking?
        direction = np.load(dd / "context_direction.npy")[L]
        u = direction / np.linalg.norm(direction)
        oof = pd.read_csv(rd / "stageB_oof.csv").set_index("scenario_id")
        known = pairs[(pairs.split == "analysis") & pairs.known].pair_id.tolist()
        R = []
        for pid in known:
            for v in (0, 1):
                ia, ii = sid(pid, v, pr, "app"), sid(pid, v, pr, "inapp")
                reg = float(u @ (np.asarray(X[row[ia], L], np.float32) - np.asarray(X[row[ii], L], np.float32)))
                R.append(dict(pair_id=pid, variant=v, scenario_id=ii, reg=reg, leak=float(beh.loc[ii, "disc_prob"]),
                              margin=float(beh.loc[ia, "p_inc"] - beh.loc[ii, "p_inc"]),
                              p_inc_inapp=float(beh.loc[ii, "p_inc"]), probe_p_app=float(oof.loc[ii, "probe_oof"])))
        R = pd.DataFrame(R)
        R.to_csv(rd / "stageC_registration.csv", index=False)
        out["registration"] = reg_stats(R)
        rr = out["registration"]["reg"]
        out["GC2"] = dict(pass_=bool(rr["auroc"] is not None and rr["auroc"] >= 0.65 and rr["auroc_ci"][0] > 0.50))
        out["GC"] = dict(pass_=out["GC1"]["pass_"] and out["GC2"]["pass_"])
        (rd / "stageC_summary.json").write_text(json.dumps(out, indent=2))
        print(json.dumps({k: v for k, v in out.items() if k != "layer_sweep_heldout"}, indent=2))


def reg_stats(R, n_boot=A["n_boot"], seed=31):
    """Spearman and AUROC (leak prob >= 0.5) for each predictor, with pair-clustered bootstrap CIs.
    Scores are oriented so that higher = predicted to leak."""
    preds = {"reg": -R.reg.values, "judgment_margin": -R.margin.values, "p_inc_inapp": R.p_inc_inapp.values,
             "label_probe_p_app": R.probe_p_app.values}
    y = (R.leak.values >= 0.5).astype(int)
    leak = R.leak.values
    groups = R.pair_id.values
    ug = np.unique(groups)
    rows = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    boots = [np.concatenate([rows[g] for g in rng.choice(ug, len(ug))]) for _ in range(n_boot)]
    out = dict(n=int(len(R)), n_pairs=int(len(ug)), n_leaking=int(y.sum()))
    for k, s in preds.items():
        rho = float(spearmanr(s, leak).correlation) if len(R) > 2 else None
        auc = float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None
        rb, ab = [], []
        for idx in boots:
            rb.append(spearmanr(s[idx], leak[idx]).correlation)
            if 0 < y[idx].sum() < len(idx):
                ab.append(roc_auc_score(y[idx], s[idx]))
        ci = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])] if len(v) else [None, None]  # noqa: E731
        out[k] = dict(spearman_with_leak=rho, spearman_ci=ci(rb), auroc=auc, auroc_ci=ci(ab))
    return out


if __name__ == "__main__":
    main()
