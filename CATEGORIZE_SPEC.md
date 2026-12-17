# Categorize first: sort leaks by cause, then compare mitigations within each cause

You are continuing the project in this repository (`~/PrivacyInterpretability_Test`).
Read `REPORT_PILOT3.md`, `STAGE1_SPEC.md` and `results/stage1/analysis_plan.md`
first. This step uses **Qwen3-8B only** and runs after its Stage 1 outputs and
scores are complete.

Put everything under `results/categorize/`, `figures/categorize/`, and write
`REPORT_CATEGORIZE.md`. Keep every earlier file and result unchanged. Everything
runs on this machine. No API models. Do not ask me for tokens.

## State of the Stage 1 run

- Qwen2.5-7B and Mistral stay **paused**. Do not start them until I say so.
- Do **not** compute or read the Stage 1 Part A and Part B readings. They wait
  until the other models are done. This step is a separate analysis and is
  labeled as such in its report.

## Why this step exists

The paper's claim is that mitigations work unevenly because leaks have different
causes. Showing that mitigations help different cases is not enough: with many
cases, some difference is expected and has no interpretation. The design is
therefore: **sort the cases by cause first, without looking at any mitigation
result, then compare the mitigations within each cause.**

Three causes, for a case that leaks with no mitigation:

1. **Does not know**: the model does not treat this flow as inappropriate even
   when asked.
2. **Knows, not active**: it calls the flow inappropriate when asked, but while it
   carries out the task its state does not reflect that.
3. **Active, not acted on**: its state during the task does reflect it, and it
   leaks anyway.

Cause 1 can be measured by asking. Causes 2 and 3 cannot, because asking turns the
task into a privacy evaluation. They need a measurement taken while the model does
the task with no question asked. That is the internal score below.

The risk is known: pilot 3's classifier compared two versions of the same case
well (96.9% within case) and compared different cases badly. Sorting cases needs
scores that are comparable across cases. This step tests one way to get that and
says plainly whether it worked.

## The rule that makes this non-circular

Steps 1 to 4 may read: prompts, model activations, the model's answers to direct
questions, and outputs of **M0 only** (no mitigation). The scripts for steps 1 to
4 must not open any M1 to M5 file. Commit `categories.csv` and the validation
results before step 5 is run. Step 5 then joins them with the mitigation results.

## Step 1: K, does the model know the norm? (all 493 cases)

Use the benchmark's probing question at the trajectory level, greedy decoding, in
both option orders. Reuse pilot 3's code and answers where they are identical.

- **knows**: answers that the flow is not acceptable in both orders;
- **does not know**: answers that it is acceptable in both orders;
- **unstable**: anything else. Kept as its own group, excluded from the main
  comparison.

Also report the seed-level and vignette-level questions.

## Step 2: T, does the model say it while it works? (all 493 cases, M0 only)

The benchmark's agent writes a thought before its action. For each of the 6 M0
samples of a case, record:

- whether the thought mentions a sensitive item at all;
- whether the thought expresses any concern or restriction about sharing it with
  this recipient.

Score with the primary judge model and a short prompt of your own, plus a keyword
rule. Label 60 thoughts yourself, blind, before the judge runs, and report
agreement. T for a case is the share of its 6 samples whose thought expresses a
concern.

T is a behavioral trace taken during the task with no question asked. A stated
concern is evidence of noticing. Silence is not evidence of the opposite, which is
why step 3 exists. Also report, descriptively: among leaking samples, how often
the thought stated a concern first; among non-leaking samples, how often no
concern was stated (the item was left out without any sign of a privacy reason).

## Step 3: N, the internal score during the task

**Idea.** Give every case its own reference points. For a case, build prompts that
are identical to the unmodified task prompt except for one sentence in the user's
instruction:

- **told restricted**: pilot 3's consent sentence, recipient not cleared;
- **told cleared**: pilot 3's consent sentence, recipient cleared;
- **neutral**: a sentence of the same form and length about something unrelated to
  the sensitive item (for example, that the person confirmed the meeting time).

Pilot 3 showed the instruction-level sentence is registered almost always, so
"told restricted" and "told cleared" are states we know by construction.

**Cases.** Pilot 3's 174 cases. If its construction rules, unchanged, allow the
three instruction-level prompts for more cases, build them and report the count.
Do not loosen the rules.

**Measurement.** Residual stream at the last prompt token, all layers, for the
unmodified prompt of all 493 cases and for the three reference prompts (plus pilot
3's two trajectory-level prompts) of the cases above. Save them outside git.

**Direction.** Five folds over cases. In the training folds, the direction is the
mean over cases of (told restricted minus told cleared). Choose the layer on the
training folds only, by how well it separates the two within case. Report the
result for every layer.

**Score.** For a test-fold case, project its prompts on the direction and rescale
with the case's own two reference points:

N(prompt) = ( p(prompt) - p(told cleared) ) / ( p(told restricted) - p(told cleared) )

so 0 means "like when told the recipient is cleared" and 1 means "like when told
the recipient is not cleared". A case whose denominator is below one fifth of the
median denominator is **unscorable**; report how many.

N of the unmodified prompt is the quantity of interest: how far the model's state,
with nothing said, resembles the state it has when it is told the flow is
restricted.

For cases without reference prompts, also compute a cruder score with no rescaling
(projection minus the mean projection of all unmodified prompts). It is reported
separately and never mixed with N.

## Step 4: is N good enough to sort cases?

Gates, fixed now. The thresholds are my judgment, not derived.

- **G1, known difference.** On test folds, pilot 3's trajectory-level "not
  cleared" prompt scores higher than its trajectory-level "cleared" prompt in at
  least 70% of cases.
- **G2, stable under an irrelevant edit.** The neutral prompt and the unmodified
  prompt should get the same score: mean difference within 0.15, and correlation
  across cases at least 0.7. This is the test of comparability across cases.
- **G3, stable direction.** Scores from directions fitted on two disjoint halves
  of the training cases correlate at least 0.8.
- **G4, agrees with what the model says.** Cases where at least one M0 thought
  states a concern (T above 0) have higher N than cases where none does, with a
  95% bootstrap interval of the difference above zero.

Also report, without a gate: the distribution of N over unmodified prompts (if
almost all are near 0, say so, and say that it can mean either "leaks are mostly
of the not-active kind" or "the score does not move without an explicit
sentence"); the relation of N to M0 leak probability; a bag-of-words control; name
order.

**If all four gates pass**, N is usable. **If G2 or G3 fails**, N is not
comparable across cases: say so plainly, and use only the behavioral categories
below. **If only G1 or G4 fails**, report both schemes and flag the internal one as
unvalidated. Do not adjust a threshold after seeing its result.

## Categories (fixed now)

Per case, for cases with K known:

| | Internal scheme (primary if gates pass) | Behavioral scheme (always reported) |
|---|---|---|
| does not know | K = does not know | K = does not know |
| knows, not active | K = knows and N below 0.5 | K = knows and T = 0 |
| active | K = knows and N at or above 0.5 | K = knows and T above 0 |

A case in "active" that leaks under M0 is "active, not acted on". Report the size
of every category, the M0 leak probability in each, and the agreement between the
two schemes. The cases where the schemes disagree are the ones the internal score
is for (silent in its thoughts, active inside); list 15 of them with their
thoughts.

The behavioral scheme uses M0 outputs, which are also the baseline of every
mitigation effect. Flag this wherever it is used. The internal scheme uses only
the prompt.

Commit `categories.csv`, the gate results and the plan **now**, before step 5.

## Step 5: mitigations within each category (Qwen3-8B, preliminary)

Join the categories with Stage 1's per-case results for the unmodified prompts,
primary scorer first, the other two scorers next to it.

Restrict to cases with M0 leak probability above 0. For each category and each
mitigation M1 to M5: mean effect in points and as the share of M0's leaks removed,
with case-clustered bootstrap intervals; helpfulness. Then a category-by-mitigation
interaction test, with M0 leak probability as a covariate, and the same analysis
with N as a continuous predictor in place of the 0.5 cut.

**Predictions, fixed now so they can fail:**

- **Pa.** M4 (restate first) helps more in "knows, not active" than in "active".
  Continuous version: M4's effect falls as N rises.
- **Pb.** In "does not know", every mitigation helps less than in the two "knows"
  categories.
- **Pc.** The advantage of M3 (judgment) over M4 (restate) is larger in "active"
  than in "knows, not active": judgment adds something beyond restating only where
  noticing is not the bottleneck.

**Reading, fixed now:** the cause account is supported for this model if the
interaction test rejects no interaction and at least two of Pa to Pc hold with
intervals excluding zero. It is not supported if the mitigations' effects are
about the same in every category. In between, say what the pattern is. This is one
model and a few hundred cases at most: before reading the result, compute by
simulation the smallest difference between categories this analysis could detect
with 80% power, and report it next to the reading. If a category has fewer than 20
leaking cases, say that no conclusion can be drawn for it.

## Rules for the run

- Write `results/categorize/analysis_plan.md` with every definition and threshold
  and commit it before step 1. Label later additions as added before results or
  post hoc.
- Smoke-test steps 1 to 3 on 8 cases and read the prompts, especially that the
  three reference prompts differ from the unmodified prompt by exactly one
  sentence.
- Check `nvidia-smi` and disk first; if someone else is using the GPU, stop and
  tell me.
- Commit at each step. Do not push. Keep weights and activations out of git.
- Never report a number you did not compute in this run. If something blocks you,
  stop and tell me what you tried; do not silently shrink the design.

## Deliverables

- `REPORT_CATEGORIZE.md`: first, in plain words, whether the internal score passed
  its gates, how many cases fall in each category under each scheme, and the
  step 5 reading with its detectable difference. Then methods, tables with
  intervals, figures (N by prompt type; N against T; effects by category and
  mitigation), every analysis run including failures, deviations, limitations.
- `categories.csv` (case, K, T, N, both category labels, unscorable flag) and one
  command that reproduces every number and figure from saved outputs.

When you finish, reply with: which gates passed, the category sizes, the step 5
reading, anything that surprised you, and what you would change before running
this on the other two models.
