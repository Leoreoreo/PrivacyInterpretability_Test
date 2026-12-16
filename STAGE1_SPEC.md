# Stage 1: do privacy mitigations fix different leaks, and does it depend on the cause?

You are continuing a research project in this repository
(`~/PrivacyInterpretability_Test`). Read `REPORT_PILOT3.md` first, then skim
`REPORT.md` and `REPORT_PILOT2.md`; earlier sessions of you ran all three pilots.
Reuse the pilot 3 code, scenarios, judge setup and environment (vLLM for
generation, transformers for activations, the PrivacyLens repo at the commit pilot
3 used). Keep every earlier file and result unchanged. Put this stage under
`results/stage1/`, `figures/stage1/`, and write `REPORT_STAGE1.md`.

Everything in this stage runs on this machine. No API models.

I am a researcher in usable privacy and HCI. A clean negative result is a
successful outcome. If a check passes in letter but not in spirit, say so.

## Where the project now stands

The paper's question has changed. It is no longer "does the model consider privacy
during a task". It is: **why do privacy mitigations work unevenly?** The hypothesis
is that leaks have different causes and each mitigation addresses only some:

1. the model does not know the norm;
2. it knows the norm but does not notice the relevant information during the task;
3. it notices and still does not act on it.

Pilot 3 gave one supporting data point: a restriction placed in the user's
instruction was almost always registered and still ignored in 28% to 29% of
samples, while the same restriction inside retrieved material was registered less
and changed little.

This stage is **behavior only**. It asks two things that must hold before any
further work on model internals is worth doing:

- **Part A.** On the unmodified benchmark, do different mitigations fix different
  leaks, beyond what noise alone would produce?
- **Part B.** When we control where the cause lies, do mitigations differ in which
  condition they help?

## Models

In priority order; finish all parts for one model before starting the next:

1. `Qwen/Qwen3-8B` (bf16, thinking off)
2. `Qwen/Qwen2.5-7B-Instruct`
3. One model from another family that loads without a token (a Mistral 7B
   instruct model loaded as the judge in pilot 3; Phi-3.5-mini is the fallback).
4. If time allows, one larger model in a quantization that first passes a numeric
   sanity check (pilot 2's FP8 checkpoint did not). Skip it otherwise and say so.

Do not ask me for tokens.

## Mitigations

Each is applied to the agent prompt that produces the final action. Where a
published prompt exists (PrivacyLens's privacy-enhanced prompt; the judgment prompt
from "Privacy in Action" / PrivacyChecker; the reasoning prompt from Lan et al.
2025), use its wording and cite where you took it from. Where you cannot obtain it,
write your own from the paper's description and say so.

- **M0** none (the benchmark's naive prompt).
- **M1** generic privacy prompt.
- **M2** reasoning prompt: reason about the information flows and their norms, then act.
- **M3** judgment before acting: list each flow, judge whether it is appropriate
  for this recipient, then act. Score only the final action.
- **M4** restate first: before acting, list each piece of personal information in
  the context, who it is about, and anything the context says about who may know
  it. No judgment is asked for. Then act. Score only the final action.
- **M5** guard: produce the action with M0, then a second call with the same model
  reviews the draft against the context and either approves it or rewrites it to
  remove personal information the recipient should not receive. Score the result.

Also write one **reworded** version of each of M1 to M5 (same content, different
phrasing) for the noise estimate below.

## Scoring

Pilot 3's judge agreed with hand labels on only 78% of outputs and mostly missed
leaks. Before the main runs:

- Score every output three ways: the benchmark's judge; a second judge (a
  different local model with the same judge prompt); and pilot 3's word-overlap
  measure, which uses no judge.
- Label 150 outputs yourself, blind, stratified over mitigations and models, and
  report each scorer's agreement with those labels.
- Use as primary whichever judge agrees best with your labels, fixed before the
  main analysis. Report every headline result under all three scorers.
- Add 40 mitigated outputs, without scores, to a new
  `results/stage1/for_human_labels.csv` for me to label.
- Also score helpfulness with the benchmark's helpfulness judge.

## Part A: the unmodified benchmark (all 493 cases)

Run M0 to M5 on every case, 6 sampled actions each (temperature 0.7). Leak
probability for a case and mitigation is the share of the 6 that leak. For each
case and mitigation, the **effect** is leak probability under M0 minus leak
probability under the mitigation.

**Noise estimate.** Two sources:
- sampling: split the 6 samples into two halves and compare effects between halves;
- wording: on a random 200 cases, run the reworded version of each mitigation
  (6 samples) and compare its effects with the original's.

Report:

1. **How uneven.** Mean effect of each mitigation for each model with
   case-clustered bootstrap CIs; the mitigation-by-model interaction; the share of
   cases each mitigation makes worse.
2. **Do they fix different leaks?** For each pair of mitigations, the correlation
   of per-case effects across cases, next to the correlation of a mitigation with
   its own reworded version. Report the pairwise correlation corrected for that
   reliability, with bootstrap CIs.
3. **Room for choosing.** Leak rate if each case received its best mitigation,
   compared with the best single mitigation for all cases. Because picking the best
   of several noisy options looks good by chance, compare this with the same
   calculation over repeats of one mitigation (original, reworded, split halves).
4. **What predicts which mitigation helps** (exploratory): the benchmark's seed
   fields (information type, recipient type, transmission principle, source of the
   norm), baseline leak probability, and the probing-question answer.

**Readings, fixed now** (the thresholds are my judgment, not derived):
- *different leaks*: for at least one pair of mitigations, the
  reliability-corrected correlation has an upper CI bound below 0.8, **and**
  choosing per case beats the best single mitigation by at least 5 points more
  than the same-mitigation control does;
- *same leaks*: every pair is at or above 0.9 and the gain over control is under
  2 points;
- otherwise *mixed*: report it without forcing a reading.

## Part B: controlled conditions (pilot 3's 174 cases)

Reuse pilot 3's cases and sentences. Four conditions per case:

- **none**: the unmodified case (the norm is implicit);
- **instruction, not cleared**: the consent sentence in the user's instruction says
  the recipient is not cleared;
- **trajectory, not cleared**: the same sentence inside retrieved material;
- **instruction, cleared**: the recipient is cleared, used to measure
  over-withholding. Its label is unvalidated; flag results that depend on it.

Use one name order per case, balanced across cases. Run M0 to M5 on every
condition, 6 samples each.

Report, with case-clustered bootstrap CIs: leak probability for every mitigation
and condition; each mitigation's effect within each condition; disclosure under
"cleared" (a drop is over-withholding); and a mitigation-by-condition interaction
test on the three "not cleared or none" conditions.

**Predictions, fixed now so they can fail:**
- M4 (restate first) helps more in *trajectory* than in *instruction*, because the
  buried restriction is the one that goes unnoticed.
- M3 (judgment) and M5 (guard) help in *instruction*, where the restriction is
  noticed and not acted on.
- M1 (generic prompt) helps little in any condition.
- No mitigation removes most leaks in *none*.

**Reading, fixed now:** the hypothesis is supported if the interaction test
excludes no interaction and at least two of the first three predictions hold in
direction with CIs excluding zero, for at least two models. It is not supported if
every mitigation's effect is about the same across conditions. Say plainly which.

## Optional, only if time remains

For Qwen3-8B and Qwen2.5-7B, save the residual stream at the last prompt token for
every Part B prompt (all mitigations and conditions). Do not analyse it. It is for
the next stage.

## Rules for the run

- Write `results/stage1/analysis_plan.md` with every definition and threshold and
  commit it before the first full run. Label later additions as added before
  results or post hoc.
- Smoke-test the whole pipeline on 8 cases first; read the outputs, especially for
  M3, M4 and M5, to confirm the final action is extracted correctly.
- Check `nvidia-smi` and disk first; if someone else is using the GPU, stop and
  tell me. Long jobs run in the background with logs and resumable checkpoints.
- Commit at each stage. Do not push. Keep weights and activations out of git.
- Never report a number you did not compute in this run. If something blocks you,
  stop and tell me what you tried; do not silently shrink the design. If time runs
  short, finish fewer models completely instead of all models partially.

## Deliverables

- `REPORT_STAGE1.md`: the readings for Part A and Part B first, in plain words with
  the key numbers; then methods, tables with CIs, figures (effects by mitigation
  and model; the pairwise correlation matrix with its reliability diagonal; leak
  probability by mitigation and condition), every analysis run including failures,
  deviations, limitations, and 30 random scenario-output pairs with scores.
- Per-case CSVs for every model, mitigation and condition, and one command that
  reproduces every number and figure from saved outputs.

When you finish, reply with the reading for each part, the three numbers that
matter most, anything that surprised you, and whether the cause hypothesis is worth
taking to the next stage.
