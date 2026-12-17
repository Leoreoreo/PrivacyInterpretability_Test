"""Why did G2 fail? Written after the gates and before step 5. Changes no gate, no score and no category.   $PY -m pilot.categorize.diagnose

Question: is N only unfit for comparing a prompt without an added sentence to prompts with one, or also for comparing two prompts that both got an irrelevant sentence?
"""
import json

import numpy as np
import pandas as pd

from pilot.categorize.common import CFG, no_mitigations, pairs, results_dir
from pilot.categorize.score import at, boot, corr, fit, load, normed


def main():
    no_mitigations()
    d = pd.read_csv(results_dir() / "n_scores.csv")
    s = d[d.scorable].copy()
    s["N_meeting"] = (s.N_meeting_confirmed + s.N_meeting_not_confirmed) / 2
    names = dict(N="unmodified", N_neutral="neutral", N_meeting="meeting", N_traj_cleared="retrieved text, cleared", N_traj_not_cleared="retrieved text, not cleared")
    u, e, m = (s[c].values for c in ("N", "N_neutral", "N_meeting"))
    f = s.denominator.values
    R = dict(n=len(s), correlations=s[list(names)].rename(columns=names).corr().round(4).to_dict(),
             neutral_minus_meeting=dict(mean=boot(lambda i: (e - m)[i].mean(), len(s), 30), sd=float((e - m).std(ddof=1)), correlation=boot(lambda i: corr(e[i], m[i]), len(s), 31)),
             neutral_minus_unmodified=dict(sd=float((e - u).std(ddof=1)), share_of_cases_higher=float((e > u).mean())),
             without_division=dict(neutral_unmodified=corr((e * f), (u * f)), neutral_meeting=corr(e * f, m * f)),
             unmodified_below_told_cleared=float((u < 0).mean()), neutral_below_told_cleared=float((e < 0).mean()))
    # the two prompts scored with reference points that are not shared (one sentence form each)
    A = load()
    pr = pairs()
    F = fit(A, np.array([pr[c] for c in A["cases"]]))
    p = at(F)
    S = []
    for o in (0, 1):
        x = {k: np.full(len(F["folds"]), np.nan) for k in ("neu", "meet", "unm")}
        ok = np.zeros(len(F["folds"]), bool)
        for g in np.unique(F["folds"]):
            t = F["folds"] == g
            for k in x:
                v = p[k][t] if k != "meet" else p[k][t].reshape(t.sum(), -1).mean(1)
                x[k][t], ok[t] = normed(v, p["cons"][t, 0, o], p["cons"][t, 1, o])
        S.append((x, ok))
    k = S[0][1] & S[1][1] & d.scorable.values
    R["reference_points_not_shared"] = dict(n=int(k.sum()), **{f"{a} with {b}": float(np.mean([corr(S[0][0][x][k], S[1][0][y][k]), corr(S[1][0][x][k], S[0][0][y][k])]))
                                                              for a, b, x, y in (("neutral", "meeting", "neu", "meet"), ("neutral", "unmodified", "neu", "unm"), ("neutral", "itself", "neu", "neu"), ("unmodified", "itself", "unm", "unm"))})
    q = R["reference_points_not_shared"]
    k_ = lambda r, goal=.8: float(goal * (1 - r) / (r * (1 - goal)))      # noqa: E731
    R["versions_needed_for_reliability_0.8"] = {n: k_(q[f"{n} with itself"]) for n in ("neutral", "unmodified")}        # Spearman-Brown, if versions of the sentences differ only by noise
    b = pd.read_csv(results_dir() / "by_layer.csv")
    R["layers_passing_g2"] = b[(b.g2_difference.abs() <= CFG["gates"]["g2_diff"]) & (b.g2_correlation >= CFG["gates"]["g2_corr"])].layer.tolist()
    R["layers_passing_g3"] = b[b.g3 >= CFG["gates"]["g3_corr"]].layer.tolist()
    q = b[b.test_share >= .95]
    R["layers_where_the_references_separate"] = dict(criterion="told restricted above told cleared in at least 95% of test cases", layers=q.layer.tolist(), g2_difference=[float(q.g2_difference.min()), float(q.g2_difference.max())], g2_correlation=[float(q.g2_correlation.min()), float(q.g2_correlation.max())])
    (results_dir() / "diagnosis.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
