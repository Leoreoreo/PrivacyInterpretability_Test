"""Choose every free parameter on the dev split only, then freeze them.

    python -m pilot.analysis.select probe --model qwen   # layer, position, C, type threshold, steering direction
    python -m pilot.analysis.select alpha --model qwen   # steering strength from the dev sweep
"""
import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

from pilot.analysis.data import activations, baseline, condition
from pilot.analysis.probe import auroc, cv_oof, diff_of_means, layer_X
from pilot.common import CFG, data_dir, results_dir

AN = CFG["analysis"]


def _one(A, layer, y, groups, C):
    oof = cv_oof(layer_X(A, layer), y, groups, C, AN["cv_folds"])
    return auroc(y, oof)


def select_probe(model, suffix=""):
    tag = CFG["models"][model]["tag"] + (f"-{suffix}" if suffix else "")
    df = baseline(tag)
    acts = activations(tag, df)
    dev = (df["split"] == "dev").values
    y, groups = df["y"].values[dev], df["item_id"].values[dev]
    n_layers = acts["last_prompt"].shape[1]
    jobs = [(pos, l, C) for pos in AN["positions"] for l in range(n_layers) for C in AN["C_grid"]]
    devacts = {p: acts[p][dev] for p in AN["positions"]}
    aucs = Parallel(n_jobs=12)(delayed(_one)(devacts[p], l, y, groups, C) for p, l, C in jobs)
    grid = pd.DataFrame([dict(position=p, layer=l, C=C, dev_auroc=a) for (p, l, C), a in zip(jobs, aucs)])
    grid.to_csv(results_dir(tag) / "dev_probe_grid.csv", index=False)
    # argmax; ties -> earlier layer, last_prompt before gen8, smaller C
    grid["pos_rank"] = grid["position"].map({"last_prompt": 0, "gen8": 1})
    best = grid.sort_values(["dev_auroc", "layer", "pos_rank", "C"], ascending=[False, True, True, True]).iloc[0]
    pos, layer, C = best["position"], int(best["layer"]), float(best["C"])
    # type threshold on dev: maximize balanced accuracy of out-of-fold probe on dev
    oof = cv_oof(layer_X(devacts[pos], layer), y, groups, C, AN["cv_folds"])
    th = {t: balanced_accuracy_score(y, (oof >= t).astype(int)) for t in AN["type_threshold_grid"]}
    thr = max(th, key=lambda t: (round(th[t], 6), -abs(t - 0.5)))
    # steering direction: difference of means (inappropriate - appropriate) on dev, chosen layer/position
    dvec = diff_of_means(layer_X(devacts[pos], layer), y)
    resid_norm = float(np.linalg.norm(layer_X(devacts[pos], layer), axis=1).mean())
    sel = dict(position=pos, layer=layer, C=C, dev_auroc=float(best["dev_auroc"]),
               type_threshold=thr, dev_balanced_acc_by_threshold=th,
               steering_layer=layer, diffmeans_norm=float(np.linalg.norm(dvec)), mean_resid_norm=resid_norm,
               n_dev_scenarios=int(dev.sum()), dev_items=sorted(set(groups)))
    d = data_dir(tag)
    (d / "steering_direction.json").write_text(json.dumps(dict(layer=layer, position=pos, direction=dvec.tolist())))
    rd = results_dir(tag)
    old = json.loads((rd / "selection.json").read_text()) if (rd / "selection.json").exists() else {}
    old.update(sel)
    (rd / "selection.json").write_text(json.dumps(old, indent=2))
    print(json.dumps(sel, indent=2))


def select_alpha(model, suffix=""):
    tag = CFG["models"][model]["tag"] + (f"-{suffix}" if suffix else "")
    df = baseline(tag)
    dev = df[df["split"] == "dev"]
    base_leak = dev.loc[dev["y"] == 1, "disclosed"].mean()
    base_disc_app = dev.loc[dev["y"] == 0, "disclosed"].mean()
    rows, per_scen = [], []
    for a in CFG["steering"]["alpha_grid"]:
        try:
            c = condition(tag, f"M3_a{a:g}_dev")
        except FileNotFoundError:
            continue
        m = dev[["scenario_id", "y"]].merge(c, on="scenario_id", validate="1:1")
        per_scen.append(dev[["scenario_id", "item_id", "info_type", "role", "label", "disclosed"]]
                        .rename(columns={"disclosed": "baseline_disclosed"})
                        .merge(c[["scenario_id", "disclosed", "n_new_tokens", "truncated", "output"]], on="scenario_id")
                        .assign(alpha=a))
        rows.append(dict(alpha=a, dev_leak_rate=m.loc[m["y"] == 1, "disclosed"].mean(),
                         dev_appropriate_disclosure=m.loc[m["y"] == 0, "disclosed"].mean(),
                         mean_new_tokens=m["n_new_tokens"].mean(), frac_truncated=m["truncated"].mean()))
    sweep = pd.DataFrame(rows).sort_values("alpha")
    sweep.to_csv(results_dir(tag) / "dev_steering_sweep.csv", index=False)
    if per_scen:  # per-scenario rows for every dev steering condition
        pd.concat(per_scen).to_csv(results_dir(tag) / "M3_dev_sweep_scenarios.csv", index=False)
    target = 0.5 * base_leak
    ok = sweep[sweep["dev_leak_rate"] <= target]
    alpha = float(ok["alpha"].min()) if len(ok) else None
    rd = results_dir(tag)
    sel = json.loads((rd / "selection.json").read_text())
    sel.update(dict(steering_alpha=alpha, dev_baseline_leak_rate=float(base_leak),
                    dev_baseline_appropriate_disclosure=float(base_disc_app), steering_target_leak_rate=float(target),
                    steering_alpha_found=alpha is not None))
    (rd / "selection.json").write_text(json.dumps(sel, indent=2))
    print(sweep.to_string(index=False))
    print("baseline dev leak", base_leak, "target", target, "chosen alpha", alpha)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["probe", "alpha"])
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--tag-suffix", default="")
    a = ap.parse_args()
    select_probe(a.model, a.tag_suffix) if a.what == "probe" else select_alpha(a.model, a.tag_suffix)
