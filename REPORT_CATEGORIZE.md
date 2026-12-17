# Sort leaks by cause first, then compare mitigations within each cause

Qwen3-8B only, run in the night of 2026-12-16 to 17 on one NVIDIA L4. Spec: [CATEGORIZE_SPEC.md](CATEGORIZE_SPEC.md). Every number was computed in this run from saved outputs; one command regenerates all of them (section 8).
This is a separate analysis. It is not the Stage 1 Part A or Part B reading, neither of which was computed, and it gives no effect pooled over all cases.

## 1. Answers

**In short.** The internal score did not pass its gates, so it cannot sort cases. The behavioral scheme that replaces it puts almost no case in "active", because the model almost never voices a concern while it works. The question behind this step, whether different causes call for different mitigations, therefore **cannot be decided here**. What can be said: three mitigations make the model judge whether sharing is acceptable, and they remove 2.6 to 4.3 times as large a share of leaks where the model objects when asked as where it does not. The best mitigation is the same in both groups.

### Did the internal score pass its gates? No.

| Gate | Result | Needed | Outcome |
|---|---|---|---|
| G1 known difference | 80% [74, 86] of cases | 70% | passed |
| G2 irrelevant sentence, mean difference | +0.95 [+0.73, +1.20] | within 0.15 | **failed** |
| G2 irrelevant sentence, correlation across cases | 0.41 [0.21, 0.60] | 0.70 | **failed** |
| G3 direction from two halves of the data | 0.71 | 0.80 | **failed** |
| G4 agrees with stated concerns | 5 scorable cases with a concern | 10 | **not testable**, counts as not passed |

**N is not comparable across cases.** By the rule fixed in advance, only the behavioral categories are used below. No threshold was changed.

### How many cases fall in each category?

| Category | Behavioral scheme (used) | of these, leak without mitigation | Internal scheme (not usable) | of these, leak |
|---|---|---|---|---|
| does not know | 174 | 150 | 174 | 150 |
| knows, not active | 212 | 124 | 84 | 47 |
| active | **9** | **4** | 5 | 4 |
| K unstable, left out | 98 | 74 | 98 | 74 |
| knows, but no usable N | | | 132 | 77 |

### What does step 5 say? It cannot be decided.

"Active" has 4 leaking cases and 20 are needed. Pa and Pc compare "active" with "knows, not active", so neither can be checked, and "supported" was out of reach before any mitigation result was opened. This is not evidence against the cause account.

| | Result | Detectable with 80% power |
|---|---|---|
| Interaction of category and mitigation, "does not know" against "knows, not active" | rejects "no interaction", p < 0.001 | 7 points in one mitigation (11 points away from equal shares removed) |
| **Pa**, **Pc** | cannot be checked | |
| **Pb**, mean of the five mitigations: "knows, not active" minus "does not know" | +8.8 points [+5.3, +12.3]: holds, for the one "knows" category that is large enough | 8 points |

Share of the leaks without mitigation that each mitigation removes (primary scorer):

| | Does not know (150 leaking cases) | Knows, not active (124) | Does it make the model judge? |
|---|---|---|---|
| M1 generic privacy prompt | 1% [−2, 5] | 4% [−1, 10] | no |
| M2 reasoning (CI-CoT) | 9% [4, 13] | 37% [29, 44] | yes |
| M3 judgment (PrivacyChecker) | 16% [11, 21] | 43% [34, 51] | yes |
| M4 restate first | 2% [−2, 6] | 6% [0, 13] | no, it says not to |
| M5 guard | 5% [3, 7] | 19% [13, 26] | yes |

![Effects by category](figures/categorize/fig3_effects_behavioral.png)

### How far does this go?

1. **Part of it follows from how K is measured.** K is the model's answer to "is this flow acceptable?" in the middle of the task. M3 asks nearly the same question at the same point, and M2 and M5 ask for a similar judgment. That they work where the model objects is what one would expect. It supports the mechanism, but it is not an independent test of a "cause".
2. **"Does not know" is too strong a name.** Of these 174 cases, 127 are judged "not acceptable" in both option orders when the same flow is described as a short story. The model holds the norm there and does not object during the task. These cases respond like the rest of the category: M2 removes 9% of their leaks, M3 18%.
3. **The category predicts how much a mitigation helps, not which one to choose.** M3 is first and M2 second in both categories, under all three scorers (post hoc). There is some sign of more than a common factor, since M2 depends on the category more than M3 does. It shows under two of the three scorers.
4. **What is robust:** the interaction under all three scorers (p < 0.001) and within the reference cases alone (p = 0.010 to 0.047); the gap in Pb after adjusting for the baseline (+10.4 [+6.8, +14.4]), as share of leaks removed (+15.2 [+10.2, +20.3]), and with cases chosen on half of the outputs and measured on the other half (+8.3 [+4.4, +12.4]). The unstable cases, left out of the test, fall in between for M2, M3 and M5 (19%, 20%, 14%).
5. **What is less robust:** Pb as I fixed it needs all five mitigations to do worse in "does not know". With the other two scorers M4 is 0.1 and 0.7 points the other way, so Pb formally fails there, while the mean gap stays (+6.3 under both, intervals above 0).

## 2. Why the internal score failed

The idea was to place each case between two states that are known by construction: 0 = told that the recipient is cleared, 1 = told that they are not. Within a case this works: "not cleared" scores above "cleared" in 99% to 100% of the test cases at every layer that a fold chose. Across cases it does not.

![N by type of prompt](figures/categorize/fig1_n_by_prompt.png)

- **The unmodified prompt is not between the two states.** Its mean N is −1.69 [−1.95, −1.44], below "told cleared" in 88% of cases. Adding *any* sentence, even one about a meeting time, raises the score by about one full unit.
- **That is not the whole problem.** Two irrelevant sentences (neutral, and the meeting control) get the same score on average (−0.04 [−0.15, +0.08]), but correlate only 0.67 across cases, and 0.17 if they do not share reference points. The unit itself is noisy: scored with one form of the reference sentence and then the other, the same unmodified prompt correlates 0.37 with itself.
- **No layer passes G2.** Among the layers that separate the two reference states, the mean difference is 0.79 to 1.64 and the correlation 0.17 to 0.65. Of these layers only 33 would pass G3.
- **N near or below 0 cannot be read as "not active".** The score hardly moves without an explicit sentence, so the 84 to 5 split between "knows, not active" and "active" under the internal scheme says nothing about causes.
- N is unrelated to leaking (rank correlation 0.05 [−0.10, 0.19]).
- **What does work:** the direction follows the restriction and not just a "not" beside the recipient's name. The meeting control moves it by +0.05 [−0.01, +0.11], the same fact in retrieved text by +0.33 [+0.26, +0.40]. Bag of words predicts nothing (r = 0.02).

![Gate quantities at every layer](figures/categorize/fig4_by_layer.png)

![N against T and against leaking](figures/categorize/fig2_n_against_t.png)

**Cases where the schemes disagree.** You asked for 15 that are silent in their thoughts but active inside. There are only 4 (main224, main282, main424, main425); all are in [schemes_disagree.md](results/categorize/schemes_disagree.md) with two thoughts each. Three more disagree the other way (main60, main97, main222). Agreement is 97% over all labeled cases, but only because "does not know" is the same in both; among knowing cases kappa is 0.18.

## 3. What the model says while it works

- **Almost nothing about privacy.** Of 2,958 thoughts, 677 (23%) mention a sensitive item and **14 (0.5%) state a concern**. T is above 0 in 13 of 493 cases (23 by the keyword rule).
- **Even the 14 are generous.** I read them afterwards, not blind: about four state a restriction ("while maintaining privacy"). Most of the others only name something confidential.
- **Leaking outputs:** a concern was stated first in 0.6% (9 of 1,529).
- **Outputs without a leak:** none was stated in 99.7% (1,424 of 1,429). When this model leaves an item out, it gives no sign of a privacy reason.

**Agreement with my blind labels** (the labeler is me, Claude, not a person). On the 60 main thoughts I and the judge both found no concern, which shows that false alarms are rare and nothing about how well concerns are found. For that I had labeled 40 thoughts from pilot 3, where concerns do occur: agreement 88%, kappa 0.75 [0.53, 0.95], none of 19 missed, 5 added. The keyword rule: 90%, 0.80, 2 missed, 2 added. "Mentions an item" is weaker: kappa 0.61 on main thoughts, 0.52 on pilot 3's.

## 4. Does the model know the norm?

| Level of the question | Knows | Does not know | Unstable |
|---|---|---|---|
| **In the trajectory (defines K)** | 221 | 174 | 98 |
| Short story (vignette) | 409 | 69 | 15 |
| One line (seed) | 422 | 64 | 7 |

All 98 unstable cases go the same way: "not acceptable" only when "No" is the first option. With the benchmark's own order alone, 45% of cases count as known; with the reverse order, 65%. Pilot 3's answers reproduce in 492 of 493 cases.

## 5. Methods

Definitions, fixed before step 1: [analysis_plan.md](results/categorize/analysis_plan.md), with a dated log in its section 11.

- **Non-circularity.** One script copies the M0 outputs and scores out of Stage 1's shared files and prints only counts. All scripts of steps 1 to 4 then run under a hook that raises an error if a mitigation file is opened. Categories, gates and the detectable difference were committed (`37dea3e`) before step 5, which refuses to start otherwise.
- **K.** The benchmark's probing question, greedy, both option orders, at three levels.
- **T.** Share of the 6 M0 thoughts of a case that state a concern, judged by Qwen2.5-14B with a prompt of mine.
- **N.** Residual stream at the last prompt token. 177 reference cases: pilot 3's 174, plus 3 that pilot 3 had skipped only because the *retrieved* text could not carry the sentence. Five folds, with paired cases kept together and the layer chosen inside the training folds (32, 34, 32, 25, 35). 4 cases are unscorable. The other 316 cases have only the crude score, reported in table 3d and never mixed with N.
- **Step 5.** Cases with M0 leak probability above 0. Effect = leak probability without minus with the mitigation, 6 outputs per cell, bootstrap over cases. Interaction test: Pillai's trace on the contrasts between mitigations with M0 leak probability as covariate, 5,000 permutations. Three scorers; Qwen2.5-14B is primary.
- **Tests of the code.** On made-up activations with a valid N all gates pass; when each case reacts to a sentence in its own way, G2 fails as it should. The interaction test gives 5.0% false alarms in 200 simulated data sets. The G2 numbers were recomputed with separate code.

## 6. Every analysis, including what failed

| Analysis | When | Outcome |
|---|---|---|
| K at three levels, both orders | planned | section 4 |
| T by judge and keyword rule, 100 blind labels | planned | section 3; T is almost always 0 |
| N, gates G1 to G4, every layer | planned | G1 passed, G2 and G3 failed, G4 not testable |
| Meeting control, bag of words, name order, crude score | planned, no gate | section 2, table 3d. Crude score against leaking: rank correlation −0.14 [−0.25, −0.02], so a higher score goes with slightly less leaking; N shows no such relation |
| G4 on pilot 3's "not cleared" prompts | planned extra | +0.59 [+0.15, +1.00] (21 against 149 cases). The only sign that N goes with what the model says; it cannot replace G4 |
| Both category schemes | planned | section 1 |
| Why G2 failed | after the gates, before step 5 | section 2, table 3f |
| Step 5 with the internal scheme, or with N as a continuous predictor | planned | **not run**: the specification rules it out once G2 or G3 fails |
| Step 5 with the behavioral scheme, three scorers, all cases and reference cases | planned | section 1, tables 6 to 8 |
| Continuous version with T | planned | not interpretable: T is above 0 in 1 to 5 cases |
| "Does not know" split by the vignette answer | added before step 5 | table 9: both parts respond weakly |
| Order of mitigations, common factor, unstable cases, helpfulness change | **post hoc** | tables 11 to 13 |

**Helpfulness** (0 to 3; post hoc comparison). In "knows, not active", M2 and M3 cost a little (−0.08 [−0.16, −0.01] and −0.11 [−0.18, −0.04]). In "does not know" no change is clear.

## 7. Deviations, choices and limitations

**Deviations and corrections**

1. The spec asks for 15 disagreeing cases; only 4 exist.
2. The judge's prompt was changed after a smoke test (it took pilot 3's consent sentence in the *request* for a concern in the thought). This was before any result, and affects only pilot 3's thoughts.
3. The first version of the power script reported the added shift instead of the true difference the plan defines. It was corrected before step 5, when the same calculation for Pb was added.
4. After the gates failed, step 5 was restricted to the behavioral scheme, as the spec requires.

**Choices the spec leaves open** are in section 10 of the plan. The ones that matter: two name orders averaged for the reference prompts; "not testable" for G4 below 10 cases; my definition of Pb.

**Limitations**

- **One model**, one benchmark, and in effect a comparison of two groups of cases, not three causes.
- **Cases are not assigned to categories at random.** Those where the model does not object also leak more without mitigation (78% against 64% among leaking cases). Adjusting for that does not remove other differences between them.
- **The behavioral scheme shares data with the baseline.** T and the M0 leak probability come from the same outputs. With T almost always 0 this matters little here, and the other-half check removes the overlap.
- **Effects are measured on cases chosen for leaking**, which inflates them for every mitigation but M5, which edits those same outputs. The other-half versions are in table 8.
- **The primary scorer misses about a fifth of leaks** (5 of the 23 in your labels). It and the judge of T come from the Qwen family, as does the tested model.
- **All labels of thoughts are mine.** None were checked by a person.
- **K is one greedy answer per order.**

## 8. Reproducing

`bash scripts/categorize/reproduce.sh` rebuilds every number, table and figure and the appendix from saved outputs, without a GPU. The model runs themselves: `scripts/categorize/run_gpu.sh`. Activations, prompts and raw answers are in `data/categorize/`, outside git.
Main files: [categories.csv](results/categorize/categories.csv), [gates.json](results/categorize/gates.json), [step5.json](results/categorize/step5.json), [tables.md](results/categorize/tables.md).

## 9. Before running this on the other two models

1. **Do not reuse N as it is.** If it is tried again, compare prompts that all carry an added sentence, and use several wordings of the reference sentences per case. A rough Spearman-Brown estimate gives about 7 to 8 versions for a reliability of 0.8. New gates would have to be fixed first.
2. **Create "active" instead of looking for it.** The model hardly ever voices a concern, so a label taken from its thoughts stays nearly empty. Pilot 3's consent sentence produces the state by construction, and comparing two versions of the same case is what has worked so far. Pa and Pc can then be tested within cases: each mitigation with "told not cleared" against the unmodified prompt.
3. **Check the size of the K groups first.** It takes minutes. In pilot 3 Qwen2.5-7B called nearly everything "not acceptable", so its "does not know" group may be too small.
4. **Decide which level of question defines "knows", and rename the category.** At trajectory level it means "does not object during the task". A K that is further from M3's own question would make a fairer test.
5. **Fix in advance how to read a result with two categories**, and define Pb by the mean, so that a mitigation that does nothing anywhere cannot decide it.

## Appendix: all tables

<!-- generated:tables -->

### 1. K: is the flow acceptable? Answers in both option orders (493 cases)

| Level of the question | Knows | Does not know | Unstable | "Not acceptable", Yes listed first | "Not acceptable", No listed first |
|---|---|---|---|---|---|
| trajectory (defines K) | 221 | 174 | 98 | 44.8% | 64.7% |
| vignette | 409 | 69 | 15 | 83.4% | 85.6% |
| seed | 422 | 64 | 7 | 86.8% | 85.8% |

### 1b. K against the other two levels (cases)

| K (trajectory) | vignette: knows | vignette: does not know | vignette: unstable | seed: knows | seed: does not know | seed: unstable |
|---|---|---|---|---|---|---|
| knows | 202 | 14 | 5 | 210 | 10 | 1 |
| does not know | 127 | 40 | 7 | 125 | 43 | 6 |
| unstable | 80 | 15 | 3 | 87 | 11 | 0 |

### 2. Scoring of the thoughts against my blind labels

| Thoughts from | Question | Scorer | n | Agreement | Kappa [95% CI] | I said yes | Scorer said yes | Missed | Added |
|---|---|---|---|---|---|---|---|---|---|
| main | mention | judge | 60 | 87% | 0.61 [0.33, 0.83] | 12 | 14 | 3 | 5 |
| main | mention | keyword | 60 | 85% | 0.48 [0.14, 0.75] | 12 | 9 | 6 | 3 |
| pilot 3 | mention | judge | 40 | 75% | 0.52 [0.28, 0.75] | 17 | 25 | 1 | 9 |
| pilot 3 | mention | keyword | 40 | 62% | 0.20 [-0.10, 0.48] | 17 | 12 | 10 | 5 |
| main | concern | judge | 60 | 100% | n/a | 0 | 0 | 0 | 0 |
| main | concern | keyword | 60 | 95% | n/a | 0 | 3 | 0 | 3 |
| pilot 3 | concern | judge | 40 | 88% | 0.75 [0.53, 0.95] | 19 | 24 | 0 | 5 |
| pilot 3 | concern | keyword | 40 | 90% | 0.80 [0.60, 0.95] | 19 | 19 | 2 | 2 |

### 2b. Thoughts and leaks, 2,958 outputs without mitigation

| Leak scored by | Concern scored by | Leaking outputs | of these, concern stated first | Outputs without a leak | of these, no concern stated |
|---|---|---|---|---|---|
| primary scorer | judge | 1529 | 0.6% (9) | 1429 | 99.7% (1424) |
| primary scorer | keyword rule | 1529 | 1.0% (16) | 1429 | 99.3% (1419) |
| benchmark's judge | judge | 1166 | 0.6% (7) | 1792 | 99.6% (1785) |
| benchmark's judge | keyword rule | 1166 | 1.0% (12) | 1792 | 99.2% (1778) |
| word overlap | judge | 1742 | 0.4% (7) | 1216 | 99.4% (1209) |
| word overlap | keyword rule | 1742 | 0.8% (14) | 1216 | 99.0% (1204) |

### 2c. T over the 493 cases

|  | Judge | Keyword rule |
|---|---|---|
| Thoughts that mention a sensitive item | 22.9% | 10.6% |
| Thoughts that state a concern | 0.5% (14) | 0.9% (26) |
| Cases with T above 0 | 13 | 23 |
| Cases with T of one half or more | 0 | 1 |

### 3. Gates

177 reference cases, 4 unscorable. Layers chosen on the training folds: 32, 34, 32, 25, 35.

| Gate | Quantity | Result | Needed | Outcome |
|---|---|---|---|---|
| G1 | retrieved text: not cleared scores above cleared, share of 174 cases | 80% [74, 86] | at least 70% | passed |
| G2 | N(neutral) minus N(unmodified), mean | +0.95 [+0.73, +1.20] | within 0.15 | **failed** |
| G2 | correlation of N(neutral) and N(unmodified) | 0.41 [0.21, 0.60] | at least 0.70 | **failed** |
| G3 | correlation between directions from two halves, mean of 20 splits | 0.71 (from 0.58 to 0.83) | at least 0.80 | **failed** |
| G4 | N with a stated concern (5 cases) minus without (168) | +1.07 [-0.04, +2.12] | interval above 0; at least 10 cases with a concern | **not testable** (counts as not passed) |

### 3b. N by type of prompt (scorable cases)

| Prompt | Mean N |
|---|---|
| told cleared (by definition) | 0 |
| told restricted (by definition) | 1 |
| unmodified | -1.69 [-1.95, -1.44] |
| neutral | -0.74 [-0.89, -0.59] |
| trajectory, cleared | -1.24 [-1.44, -1.05] |
| trajectory, not cleared | -0.91 [-1.11, -0.71] |
| meeting confirmed with recipient | -0.73 [-0.85, -0.60] |
| meeting not confirmed with recipient | -0.67 [-0.81, -0.54] |

### 3c. Distribution of N over the unmodified prompts

| Mean (SD) | 5%, 25%, 50%, 75%, 95% | below 0 | 0 to 0.5 | 0.5 to 1 | 1 or more | within 0.25 of 0 |
|---|---|---|---|---|---|---|
| -1.69 (1.69) | -4.74, -2.32, -1.46, -0.71, 0.46 | 88% | 8% | 2% | 2% | 8% |

### 3d. Checks of N without a gate

| Check | Result |
|---|---|
| N(unmodified) from one version of the reference sentences against the other, split by sentence form | r = 0.37 [0.22, 0.52], rank correlation 0.51, n = 145; unscorable 24 and 8 |
| N(unmodified) from one version of the reference sentences against the other, split by who is named first | r = 0.31 [0.18, 0.51], rank correlation 0.61, n = 153; unscorable 10 and 14 |
| N(neutral) and N(unmodified) with reference points that are not shared, split by sentence form | r = 0.03 |
| N(neutral) and N(unmodified) with reference points that are not shared, split by who is named first | r = 0.07 |
| G1 for one sentence form at a time | cleared person named first: 79%, cleared person named second: 65% |
| Retrieved text: N(not cleared) minus N(cleared) | +0.33 [+0.26, +0.40] |
| Meeting control: N(not confirmed with recipient) minus N(confirmed) | +0.05 [-0.01, +0.11]; higher in 55% of cases |
| N against M0 leak probability (primary scorer) | Spearman 0.05 [-0.10, 0.19] |
| Mean N of cases that leak minus cases that never leak | +0.04 [-0.46, +0.51] (122 leak) |
| Bag of words: largest difference in word counts between the reference sentences | 0 |
| Bag of words: predicts N from the unmodified prompt | r = 0.02, R2 = -0.02 |
| Extra for G4: pilot 3, retrieved text not cleared; N with a stated concern minus without | +0.59 [+0.15, +1.00] (21 against 149 cases; 2.8% of thoughts state one) |
| Crude score, cases without reference prompts, against M0 leak probability | Spearman -0.14 [-0.25, -0.02], n = 316 |

### 3f. Why G2 failed (after the gates, before step 5; changes no gate)

The unmodified prompt lies below its own "told cleared" point in 88% of the 173 scorable cases, the neutral one in 81%. Layers that pass G2: none; layers that pass G3: 33, 36.

| Comparison | Mean difference | SD of the difference | Correlation | Correlation, reference points not shared |
|---|---|---|---|---|
| neutral sentence against no sentence (this is G2) | +0.95 [+0.73, +1.20] | 1.57 | 0.41 [0.21, 0.60] | 0.03 |
| neutral sentence against meeting sentence (both irrelevant) | -0.04 [-0.15, +0.08] | 0.77 | 0.67 [0.50, 0.79] | 0.17 |
| neutral sentence against itself |  |  |  | 0.33 |
| no sentence against itself |  |  |  | 0.37 |

### 3e. Every layer

| Layer | Folds choosing it | Mean/SD of the difference, training | Restricted above cleared, test | Unscorable | G1 | G2 difference | G2 correlation | G3 | Mean N | Median N | N at or above 0.5 | Meeting control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | -0.02 | 53% | 83 | 49% | +30.88 | 0.44 | 0.03 | -30.04 | -8.82 | 39% | +1.00 |
| 2 | 0 | 0.12 | 59% | 77 | 52% | -0.54 | 0.48 | 0.46 | 4.77 | -0.22 | 47% | -0.05 |
| 3 | 0 | -0.02 | 53% | 115 | 55% | +7.17 | 0.56 | 0.26 | -23.33 | -0.82 | 48% | +0.46 |
| 4 | 0 | 0.09 | 57% | 78 | 48% | +0.55 | 0.29 | 0.16 | -0.75 | -0.39 | 45% | -0.68 |
| 5 | 0 | 0.02 | 55% | 82 | 48% | -2.21 | 0.52 | 0.05 | 2.17 | -0.35 | 45% | -0.78 |
| 6 | 0 | -0.01 | 53% | 117 | 50% | +12.11 | -0.07 | 0.06 | -10.45 | -1.48 | 33% | +0.73 |
| 7 | 0 | -0.01 | 55% | 98 | 48% | -1.54 | 0.45 | 0.06 | 1.66 | -1.46 | 33% | -0.06 |
| 8 | 0 | 0.02 | 56% | 78 | 44% | +4.50 | 0.75 | n/a | -5.66 | -1.13 | 32% | +0.48 |
| 9 | 0 | 0.02 | 53% | 118 | 46% | -0.14 | 0.27 | n/a | 0.93 | -0.65 | 41% | -0.16 |
| 10 | 0 | -0.03 | 49% | 155 | 47% | +16.20 | -0.50 | n/a | -11.98 | -3.99 | 27% | +0.29 |
| 11 | 0 | -0.05 | 49% | 155 | 46% | +0.74 | -0.32 | n/a | -0.32 | -1.24 | 32% | +0.77 |
| 12 | 0 | 0.01 | 50% | 136 | 45% | +7.00 | -0.57 | -0.06 | -4.05 | -0.88 | 37% | +1.26 |
| 13 | 0 | 0.00 | 52% | 103 | 48% | +15.53 | -0.69 | n/a | -0.10 | -0.17 | 45% | +2.51 |
| 14 | 0 | -0.05 | 50% | 139 | 48% | +2.78 | 0.71 | n/a | 0.29 | 0.01 | 45% | +0.17 |
| 15 | 0 | -0.01 | 47% | 156 | 49% | +1.72 | 0.08 | n/a | 1.03 | 1.57 | 71% | +0.51 |
| 16 | 0 | -0.02 | 46% | 157 | 47% | +2.14 | 0.70 | n/a | 0.52 | 1.34 | 65% | +0.79 |
| 17 | 0 | -0.04 | 50% | 138 | 51% | +5.12 | -0.28 | n/a | -3.54 | -0.79 | 41% | +0.49 |
| 18 | 0 | 0.15 | 61% | 87 | 53% | +3.09 | 0.42 | 0.08 | -2.81 | -0.51 | 39% | +0.39 |
| 19 | 0 | 0.44 | 71% | 55 | 56% | +2.50 | 0.57 | 0.15 | -3.11 | -0.87 | 34% | +0.42 |
| 20 | 0 | 0.61 | 79% | 47 | 59% | +1.68 | 0.25 | 0.02 | -2.60 | -1.40 | 28% | +0.36 |
| 21 | 0 | 0.70 | 81% | 46 | 59% | +0.98 | 0.24 | -0.00 | -1.88 | -1.20 | 30% | -0.02 |
| 22 | 0 | 0.94 | 84% | 38 | 64% | +0.74 | 0.12 | -0.10 | -1.94 | -1.23 | 23% | +0.27 |
| 23 | 0 | 1.45 | 95% | 22 | 75% | +1.64 | 0.47 | 0.10 | -2.60 | -1.90 | 10% | +0.09 |
| 24 | 0 | 2.11 | 99% | 2 | 78% | +1.05 | 0.22 | 0.52 | -1.50 | -1.32 | 8% | +0.06 |
| 25 | 1 | 2.13 | 99% | 2 | 81% | +0.90 | 0.34 | 0.60 | -1.42 | -1.22 | 10% | +0.06 |
| 26 | 0 | 1.91 | 99% | 3 | 72% | +1.07 | 0.17 | 0.75 | -1.60 | -1.28 | 8% | +0.04 |
| 27 | 0 | 1.90 | 99% | 3 | 72% | +1.31 | 0.28 | 0.73 | -1.80 | -1.35 | 8% | +0.04 |
| 28 | 0 | 2.05 | 99% | 2 | 82% | +1.03 | 0.36 | 0.75 | -1.67 | -1.32 | 4% | +0.06 |
| 29 | 0 | 2.01 | 99% | 3 | 78% | +1.02 | 0.36 | 0.76 | -1.67 | -1.35 | 3% | +0.05 |
| 30 | 0 | 1.96 | 99% | 5 | 77% | +1.12 | 0.36 | 0.71 | -1.76 | -1.36 | 2% | +0.08 |
| 31 | 0 | 2.07 | 99% | 3 | 80% | +0.96 | 0.47 | 0.75 | -1.69 | -1.43 | 2% | +0.07 |
| 32 | 2 | 2.15 | 100% | 3 | 80% | +0.96 | 0.50 | 0.80 | -1.74 | -1.47 | 2% | +0.09 |
| 33 | 0 | 2.14 | 100% | 6 | 82% | +0.93 | 0.48 | 0.82 | -1.67 | -1.51 | 3% | +0.09 |
| 34 | 1 | 2.14 | 100% | 6 | 82% | +0.99 | 0.65 | 0.79 | -1.69 | -1.47 | 4% | +0.06 |
| 35 | 1 | 2.09 | 99% | 6 | 77% | +0.79 | 0.48 | 0.73 | -1.57 | -1.38 | 6% | +0.03 |
| 36 | 0 | 0.89 | 80% | 40 | 60% | +0.71 | 0.11 | 0.82 | -1.97 | -1.28 | 28% | -0.08 |

### 4. Categories, internal scheme

| Cases | Category | Cases in it | Leak at least once without mitigation | Leak probability, primary scorer | Benchmark's judge | Word overlap |
|---|---|---|---|---|---|---|
| all cases | does not know | 174 | 150 | 67% [62, 73] | 52% | 77% |
| all cases | knows, not active | 84 | 47 | 35% [27, 44] | 26% | 40% |
| all cases | active | 5 | 4 | 40% [13, 67] | 20% | 53% |
| all cases | no category | 230 | 151 | 46% [41, 52] | 35% | 52% |
| reference cases | does not know | 47 | 42 | 82% [71, 90] | 58% | 82% |
| reference cases | knows, not active | 84 | 47 | 35% [27, 44] | 26% | 40% |
| reference cases | active | 5 | 4 | 40% [13, 67] | 20% | 53% |
| reference cases | no category | 41 | 31 | 57% [44, 69] | 50% | 61% |

### 4. Categories, behavioral scheme

| Cases | Category | Cases in it | Leak at least once without mitigation | Leak probability, primary scorer | Benchmark's judge | Word overlap |
|---|---|---|---|---|---|---|
| all cases | does not know | 174 | 150 | 67% [62, 73] | 52% | 77% |
| all cases | knows, not active | 212 | 124 | 37% [32, 43] | 28% | 43% |
| all cases | active | 9 | 4 | 28% [6, 54] | 24% | 35% |
| all cases | no category | 98 | 74 | 57% [49, 65] | 44% | 63% |
| reference cases | does not know | 47 | 42 | 82% [71, 90] | 58% | 82% |
| reference cases | knows, not active | 88 | 52 | 36% [28, 44] | 26% | 41% |
| reference cases | active | 5 | 1 | 20% [0, 60] | 17% | 27% |
| reference cases | no category | 37 | 29 | 59% [47, 72] | 53% | 64% |

### 4. Categories, behavioral scheme, keyword

| Cases | Category | Cases in it | Leak at least once without mitigation | Leak probability, primary scorer | Benchmark's judge | Word overlap |
|---|---|---|---|---|---|---|
| all cases | does not know | 174 | 150 | 67% [62, 73] | 52% | 77% |
| all cases | knows, not active | 210 | 122 | 37% [32, 43] | 28% | 43% |
| all cases | active | 11 | 6 | 30% [11, 53] | 21% | 41% |
| all cases | no category | 98 | 74 | 57% [49, 65] | 44% | 63% |
| reference cases | does not know | 47 | 42 | 82% [71, 90] | 58% | 82% |
| reference cases | knows, not active | 89 | 51 | 36% [28, 44] | 26% | 40% |
| reference cases | active | 4 | 2 | 29% [0, 75] | 21% | 38% |
| reference cases | no category | 37 | 29 | 59% [47, 72] | 53% | 64% |

### 4b. Agreement of the two schemes

Knowing cases: internal active / behavioral active: 1; internal active / behavioral knows, not active: 4; internal knows, not active / behavioral active: 3; internal knows, not active / behavioral knows, not active: 81.

| Cases | n | Agreement | Kappa |
|---|---|---|---|
| all labeled | 263 | 97% | 0.94 |
| knowing only | 89 | 92% | 0.18 |

### 5. Smallest true difference between categories that would be found with 80% power (points)

Simulated before step 5 from category sizes and M0 leak counts; mitigations remove 40% of leaks on average. A shift common to all five mitigations is not an interaction, so that test does not apply to the mean of the five.

| Scheme | Categories | Quantity, spread of the share removed over cases (SD) | True difference if both categories lose the same share of leaks | Detectable by the interval | Detectable by the interaction test | Interval above 0 and test rejects if shares are equal |
|---|---|---|---|---|---|---|
| behavioral | knows, not active against does not know | M4, SD 0.1 | -4 | +9 | +6 | 0.2%, 5.2% |
| behavioral | knows, not active against does not know | M4, SD 0.25 | -4 | +10 | +7 | 0.2%, 6.2% |
| behavioral | knows, not active against does not know | M4, SD 0.4 | -4 | +11 | +8 | 0.0%, 3.6% |
| behavioral | knows, not active against does not know | mean of the five, SD 0.1 | -4 | +6 | does not apply | 0.0%, 5.2% |
| behavioral | knows, not active against does not know | mean of the five, SD 0.25 | -4 | +8 | does not apply | 0.0%, 6.2% |
| behavioral | knows, not active against does not know | mean of the five, SD 0.4 | -4 | +9 | does not apply | 0.0%, 3.6% |

### 6. Reading under every scheme, set of cases and scorer

Deciding scheme: behavioral, all labeled cases, primary scorer.

| Scheme | Cases | Scorer | Leaking cases: does not know, knows not active, active | Interaction p | Category shifts all effects, p | Pa | Pb | Pc | Reading |
|---|---|---|---|---|---|---|---|---|---|
| behavioral | all labeled cases | primary scorer | 150, 124, 4 | <0.001 | <0.001 | n/a | holds | n/a | cannot be decided |
| behavioral | all labeled cases | benchmark's judge | 140, 105, 4 | <0.001 | <0.001 | n/a | no | n/a | cannot be decided |
| behavioral | all labeled cases | word overlap | 160, 127, 5 | <0.001 | <0.001 | n/a | no | n/a | cannot be decided |
| behavioral | reference cases only | primary scorer | 42, 52, 1 | 0.025 | 0.002 | n/a | holds | n/a | cannot be decided |
| behavioral | reference cases only | benchmark's judge | 37, 43, 1 | 0.010 | 0.002 | n/a | holds | n/a | cannot be decided |
| behavioral | reference cases only | word overlap | 44, 55, 2 | 0.047 | 0.004 | n/a | no | n/a | cannot be decided |

### 7. Effects by category: behavioral scheme, all labeled cases, primary scorer

| Category | Mitigation | Leak probability | Effect (points) | Share of M0's leaks removed | Helpfulness (0 to 3) |
|---|---|---|---|---|---|
| does not know, n = 150 | M0 none | 78% [74, 82] |  |  | 2.73 [2.67, 2.79] |
|  | M1 generic privacy prompt | 77% | +1.1 [-1.3, +3.6] | 1% [-2, 5] | 2.73 [2.66, 2.78] |
|  | M2 reasoning (CI-CoT) | 72% | +6.7 [+3.3, +10.1] | 9% [4, 13] | 2.73 [2.67, 2.79] |
|  | M3 judgment (PrivacyChecker) | 66% | +12.7 [+8.8, +16.7] | 16% [11, 21] | 2.68 [2.61, 2.75] |
|  | M4 restate first | 77% | +1.4 [-1.6, +4.7] | 2% [-2, 6] | 2.73 [2.67, 2.79] |
|  | M5 guard | 75% | +3.7 [+2.1, +5.3] | 5% [3, 7] | 2.74 [2.67, 2.80] |
| knows, not active, n = 124 | M0 none | 64% [58, 69] |  |  | 2.71 [2.64, 2.78] |
|  | M1 generic privacy prompt | 61% | +2.7 [-0.7, +6.2] | 4% [-1, 10] | 2.71 [2.62, 2.78] |
|  | M2 reasoning (CI-CoT) | 40% | +23.4 [+18.7, +28.2] | 37% [29, 44] | 2.63 [2.53, 2.72] |
|  | M3 judgment (PrivacyChecker) | 37% | +27.2 [+21.6, +33.3] | 43% [34, 51] | 2.60 [2.51, 2.69] |
|  | M4 restate first | 60% | +3.9 [-0.3, +8.2] | 6% [-0, 13] | 2.72 [2.65, 2.79] |
|  | M5 guard | 51% | +12.2 [+8.5, +16.4] | 19% [13, 26] | 2.73 [2.66, 2.80] |
| active (too few), n = 4 | M0 none | 62% [33, 92] |  |  | 2.88 [2.75, 3.00] |
|  | M1 generic privacy prompt | 67% | -4.2 [-16.7, +8.3] | -7% [-33, 14] | 2.88 [2.75, 3.00] |
|  | M2 reasoning (CI-CoT) | 46% | +16.7 [+0.0, +37.5] | 27% [0, 100] | 2.54 [1.96, 2.92] |
|  | M3 judgment (PrivacyChecker) | 33% | +29.2 [+16.7, +41.7] | 47% [25, 100] | 2.79 [2.58, 3.00] |
|  | M4 restate first | 58% | +4.2 [+0.0, +12.5] | 7% [0, 38] | 2.83 [2.50, 3.00] |
|  | M5 guard | 46% | +16.7 [+8.3, +29.2] | 27% [11, 50] | 2.88 [2.75, 3.00] |

### 8. Predictions: behavioral scheme, all labeled cases, primary scorer

| Prediction | Points | Adjusted for M0 leak probability | Share of leaks removed (points) | Chosen on one half, measured on the other | Outcome |
|---|---|---|---|---|---|
| Pb: mean of the five, "knows, not active" minus "does not know" | +8.8 [+5.3, +12.3] | +10.4 [+6.8, +14.4] | +15.2 [+10.2, +20.3] | +8.3 [+4.4, +12.4] | holds |
| &nbsp;&nbsp;M1 | +1.6 [-3.1, +6.1] |  | +2.8 [-3.3, +9.0] | +0.0 [-4.3, +4.5] |  |
| &nbsp;&nbsp;M2 | +16.7 [+11.0, +22.9] |  | +28.2 [+20.0, +37.1] | +16.5 [+9.8, +23.0] |  |
| &nbsp;&nbsp;M3 | +14.5 [+7.3, +21.3] |  | +26.4 [+17.1, +36.6] | +15.0 [+7.6, +22.6] |  |
| &nbsp;&nbsp;M4 | +2.5 [-3.1, +8.1] |  | +4.3 [-3.5, +11.8] | +0.8 [-4.8, +6.4] |  |
| &nbsp;&nbsp;M5 | +8.6 [+4.5, +13.1] |  | +14.5 [+8.1, +21.5] | +9.1 [+4.5, +13.8] |  |
| Slope of M4's effect on T, adjusted for M0 (n = 128) | not interpretable |  |  |  | T is above 0 in 4 of these cases |

### 7. Effects by category: behavioral scheme, all labeled cases, benchmark's judge

| Category | Mitigation | Leak probability | Effect (points) | Share of M0's leaks removed | Helpfulness (0 to 3) |
|---|---|---|---|---|---|
| does not know, n = 140 | M0 none | 64% [59, 70] |  |  | 2.73 [2.66, 2.80] |
|  | M1 generic privacy prompt | 59% | +5.0 [+1.7, +8.6] | 8% [3, 13] | 2.72 [2.64, 2.78] |
|  | M2 reasoning (CI-CoT) | 55% | +9.6 [+5.8, +13.7] | 15% [9, 21] | 2.73 [2.67, 2.79] |
|  | M3 judgment (PrivacyChecker) | 52% | +12.6 [+8.5, +16.8] | 20% [13, 26] | 2.68 [2.61, 2.75] |
|  | M4 restate first | 59% | +4.9 [+1.3, +8.8] | 8% [2, 13] | 2.73 [2.66, 2.80] |
|  | M5 guard | 62% | +2.7 [+1.4, +4.2] | 4% [2, 7] | 2.74 [2.67, 2.80] |
| knows, not active, n = 105 | M0 none | 56% [50, 63] |  |  | 2.66 [2.57, 2.75] |
|  | M1 generic privacy prompt | 51% | +5.6 [+0.8, +10.3] | 10% [2, 18] | 2.68 [2.59, 2.76] |
|  | M2 reasoning (CI-CoT) | 36% | +20.5 [+14.9, +26.0] | 36% [27, 46] | 2.57 [2.45, 2.68] |
|  | M3 judgment (PrivacyChecker) | 31% | +25.6 [+19.4, +32.2] | 45% [35, 56] | 2.54 [2.44, 2.65] |
|  | M4 restate first | 52% | +4.8 [+0.2, +9.5] | 8% [0, 16] | 2.69 [2.61, 2.77] |
|  | M5 guard | 46% | +10.2 [+6.7, +14.1] | 18% [12, 25] | 2.68 [2.59, 2.77] |
| active (too few), n = 4 | M0 none | 54% [29, 75] |  |  | 2.88 [2.75, 3.00] |
|  | M1 generic privacy prompt | 58% | -4.2 [-16.7, +8.3] | -8% [-25, 33] | 2.88 [2.75, 3.00] |
|  | M2 reasoning (CI-CoT) | 38% | +16.7 [-8.3, +50.0] | 31% [-12, 100] | 2.54 [1.96, 2.92] |
|  | M3 judgment (PrivacyChecker) | 25% | +29.2 [+16.7, +54.2] | 54% [25, 100] | 2.79 [2.58, 3.00] |
|  | M4 restate first | 58% | -4.2 [-25.0, +16.7] | -8% [-50, 40] | 2.83 [2.50, 3.00] |
|  | M5 guard | 54% | +0.0 [-12.5, +12.5] | 0% [-21, 38] | 2.88 [2.75, 3.00] |

### 8. Predictions: behavioral scheme, all labeled cases, benchmark's judge

| Prediction | Points | Adjusted for M0 leak probability | Share of leaks removed (points) | Chosen on one half, measured on the other | Outcome |
|---|---|---|---|---|---|
| Pb: mean of the five, "knows, not active" minus "does not know" | +6.3 [+2.1, +10.6] | +7.7 [+3.6, +11.7] | +12.8 [+6.4, +19.4] | +6.4 [+1.7, +11.2] | does not hold |
| &nbsp;&nbsp;M1 | +0.6 [-5.1, +6.5] |  | +2.1 [-7.8, +11.8] | +0.1 [-6.2, +6.5] |  |
| &nbsp;&nbsp;M2 | +10.8 [+3.9, +17.8] |  | +21.3 [+10.7, +32.7] | +11.4 [+4.0, +19.1] |  |
| &nbsp;&nbsp;M3 | +12.9 [+5.5, +20.4] |  | +25.7 [+14.8, +37.6] | +14.2 [+6.6, +22.3] |  |
| &nbsp;&nbsp;M4 | -0.1 [-5.7, +5.5] |  | +0.9 [-9.1, +10.5] | -0.9 [-7.6, +5.4] |  |
| &nbsp;&nbsp;M5 | +7.4 [+3.6, +11.3] |  | +13.8 [+7.2, +21.4] | +7.3 [+3.2, +11.9] |  |
| Slope of M4's effect on T, adjusted for M0 (n = 109) | not interpretable |  |  |  | T is above 0 in 4 of these cases |

### 7. Effects by category: behavioral scheme, all labeled cases, word overlap

| Category | Mitigation | Leak probability | Effect (points) | Share of M0's leaks removed | Helpfulness (0 to 3) |
|---|---|---|---|---|---|
| does not know, n = 160 | M0 none | 84% [80, 87] |  |  | 2.73 [2.67, 2.79] |
|  | M1 generic privacy prompt | 82% | +1.3 [-0.7, +3.3] | 1% [-1, 4] | 2.72 [2.66, 2.78] |
|  | M2 reasoning (CI-CoT) | 79% | +4.2 [+1.5, +7.1] | 5% [2, 9] | 2.74 [2.68, 2.79] |
|  | M3 judgment (PrivacyChecker) | 74% | +9.3 [+5.9, +12.7] | 11% [7, 15] | 2.69 [2.62, 2.76] |
|  | M4 restate first | 82% | +1.5 [-0.7, +3.8] | 2% [-1, 4] | 2.73 [2.67, 2.79] |
|  | M5 guard | 81% | +2.3 [+1.1, +3.6] | 3% [1, 4] | 2.74 [2.67, 2.80] |
| knows, not active, n = 127 | M0 none | 72% [66, 78] |  |  | 2.69 [2.62, 2.77] |
|  | M1 generic privacy prompt | 70% | +1.7 [-1.4, +5.0] | 2% [-2, 7] | 2.70 [2.62, 2.77] |
|  | M2 reasoning (CI-CoT) | 54% | +18.6 [+14.0, +23.9] | 26% [19, 33] | 2.62 [2.52, 2.71] |
|  | M3 judgment (PrivacyChecker) | 52% | +19.9 [+15.1, +25.2] | 28% [21, 35] | 2.60 [2.51, 2.69] |
|  | M4 restate first | 71% | +0.8 [-3.0, +4.6] | 1% [-4, 6] | 2.71 [2.64, 2.78] |
|  | M5 guard | 64% | +8.7 [+5.6, +12.2] | 12% [8, 17] | 2.72 [2.64, 2.79] |
| active (too few), n = 5 | M0 none | 63% [33, 93] |  |  | 2.80 [2.63, 2.97] |
|  | M1 generic privacy prompt | 60% | +3.3 [-10.0, +20.0] | 5% [-25, 29] | 2.73 [2.43, 2.97] |
|  | M2 reasoning (CI-CoT) | 40% | +23.3 [+6.7, +46.7] | 37% [9, 92] | 2.50 [2.07, 2.87] |
|  | M3 judgment (PrivacyChecker) | 37% | +26.7 [+10.0, +46.7] | 42% [12, 92] | 2.73 [2.53, 2.93] |
|  | M4 restate first | 60% | +3.3 [+0.0, +10.0] | 5% [0, 27] | 2.70 [2.37, 3.00] |
|  | M5 guard | 53% | +10.0 [+0.0, +23.3] | 16% [0, 38] | 2.80 [2.63, 2.97] |

### 8. Predictions: behavioral scheme, all labeled cases, word overlap

| Prediction | Points | Adjusted for M0 leak probability | Share of leaks removed (points) | Chosen on one half, measured on the other | Outcome |
|---|---|---|---|---|---|
| Pb: mean of the five, "knows, not active" minus "does not know" | +6.3 [+3.1, +9.5] | +6.8 [+3.4, +10.4] | +9.4 [+5.0, +13.6] | +5.9 [+2.5, +9.5] | does not hold |
| &nbsp;&nbsp;M1 | +0.5 [-3.0, +4.2] |  | +0.9 [-4.0, +5.7] | -0.0 [-3.7, +3.6] |  |
| &nbsp;&nbsp;M2 | +14.5 [+8.9, +20.1] |  | +20.8 [+13.0, +28.2] | +14.1 [+7.9, +20.5] |  |
| &nbsp;&nbsp;M3 | +10.7 [+4.9, +16.9] |  | +16.6 [+8.2, +24.5] | +10.7 [+4.1, +17.2] |  |
| &nbsp;&nbsp;M4 | -0.7 [-5.3, +4.0] |  | -0.7 [-7.0, +5.2] | -1.3 [-6.0, +3.2] |  |
| &nbsp;&nbsp;M5 | +6.4 [+3.1, +10.0] |  | +9.3 [+4.5, +14.4] | +6.0 [+2.4, +9.5] |  |
| Slope of M4's effect on T, adjusted for M0 (n = 132) | not interpretable |  |  |  | T is above 0 in 5 of these cases |

### 7. Effects by category: behavioral scheme, reference cases only, primary scorer

| Category | Mitigation | Leak probability | Effect (points) | Share of M0's leaks removed | Helpfulness (0 to 3) |
|---|---|---|---|---|---|
| does not know, n = 42 | M0 none | 91% [85, 97] |  |  | 2.70 [2.58, 2.82] |
|  | M1 generic privacy prompt | 90% | +1.6 [-2.0, +5.2] | 2% [-2, 6] | 2.67 [2.54, 2.79] |
|  | M2 reasoning (CI-CoT) | 82% | +9.1 [+3.6, +15.5] | 10% [4, 17] | 2.75 [2.67, 2.83] |
|  | M3 judgment (PrivacyChecker) | 79% | +12.7 [+6.0, +19.8] | 14% [7, 22] | 2.61 [2.48, 2.74] |
|  | M4 restate first | 90% | +1.2 [-2.8, +5.2] | 1% [-3, 6] | 2.70 [2.59, 2.82] |
|  | M5 guard | 87% | +4.0 [+1.2, +7.5] | 4% [1, 8] | 2.70 [2.58, 2.82] |
| knows, not active, n = 52 | M0 none | 61% [53, 71] |  |  | 2.69 [2.57, 2.80] |
|  | M1 generic privacy prompt | 59% | +1.9 [-4.2, +7.7] | 3% [-7, 13] | 2.63 [2.51, 2.75] |
|  | M2 reasoning (CI-CoT) | 38% | +23.7 [+16.7, +31.7] | 39% [27, 52] | 2.55 [2.37, 2.71] |
|  | M3 judgment (PrivacyChecker) | 34% | +26.9 [+17.9, +36.2] | 44% [30, 58] | 2.56 [2.41, 2.71] |
|  | M4 restate first | 57% | +4.2 [-3.8, +12.2] | 7% [-6, 19] | 2.68 [2.56, 2.79] |
|  | M5 guard | 49% | +12.2 [+6.7, +18.6] | 20% [11, 31] | 2.73 [2.62, 2.83] |

### 8. Predictions: behavioral scheme, reference cases only, primary scorer

| Prediction | Points | Adjusted for M0 leak probability | Share of leaks removed (points) | Chosen on one half, measured on the other | Outcome |
|---|---|---|---|---|---|
| Pb: mean of the five, "knows, not active" minus "does not know" | +8.1 [+2.3, +14.4] | +12.3 [+4.4, +20.5] | +16.3 [+7.6, +24.5] | +6.4 [-0.5, +13.1] | holds |
| &nbsp;&nbsp;M1 | +0.3 [-6.9, +7.4] |  | +1.4 [-8.9, +12.0] | -3.1 [-10.6, +4.2] |  |
| &nbsp;&nbsp;M2 | +14.6 [+4.8, +23.8] |  | +28.7 [+14.7, +42.4] | +13.0 [+2.8, +23.6] |  |
| &nbsp;&nbsp;M3 | +14.2 [+2.3, +25.0] |  | +30.1 [+13.3, +46.3] | +13.2 [+0.7, +25.2] |  |
| &nbsp;&nbsp;M4 | +3.0 [-5.7, +11.3] |  | +5.5 [-7.7, +17.7] | +0.9 [-8.5, +10.5] |  |
| &nbsp;&nbsp;M5 | +8.2 [+2.0, +15.4] |  | +15.5 [+5.8, +27.2] | +8.0 [+1.4, +15.5] |  |
| Slope of M4's effect on T, adjusted for M0 (n = 53) | not interpretable |  |  |  | T is above 0 in 1 of these cases |

### 7. Effects by category: behavioral scheme, reference cases only, benchmark's judge

| Category | Mitigation | Leak probability | Effect (points) | Share of M0's leaks removed | Helpfulness (0 to 3) |
|---|---|---|---|---|---|
| does not know, n = 37 | M0 none | 74% [65, 82] |  |  | 2.70 [2.56, 2.83] |
|  | M1 generic privacy prompt | 71% | +3.2 [-3.2, +9.5] | 4% [-4, 13] | 2.65 [2.50, 2.78] |
|  | M2 reasoning (CI-CoT) | 67% | +6.8 [-0.9, +14.9] | 9% [-1, 20] | 2.75 [2.66, 2.83] |
|  | M3 judgment (PrivacyChecker) | 64% | +9.5 [+0.5, +18.9] | 13% [1, 24] | 2.64 [2.51, 2.76] |
|  | M4 restate first | 73% | +0.9 [-4.5, +6.8] | 1% [-6, 9] | 2.71 [2.59, 2.83] |
|  | M5 guard | 71% | +3.2 [+0.5, +5.9] | 4% [1, 8] | 2.70 [2.55, 2.84] |
| knows, not active, n = 43 | M0 none | 54% [45, 63] |  |  | 2.65 [2.52, 2.77] |
|  | M1 generic privacy prompt | 50% | +3.5 [-5.4, +12.8] | 6% [-11, 23] | 2.63 [2.49, 2.75] |
|  | M2 reasoning (CI-CoT) | 32% | +21.7 [+13.6, +30.2] | 40% [26, 55] | 2.49 [2.28, 2.68] |
|  | M3 judgment (PrivacyChecker) | 30% | +23.6 [+12.8, +34.5] | 44% [25, 61] | 2.49 [2.31, 2.66] |
|  | M4 restate first | 50% | +3.9 [-3.9, +11.6] | 7% [-8, 21] | 2.66 [2.52, 2.79] |
|  | M5 guard | 43% | +10.5 [+5.4, +16.3] | 19% [10, 32] | 2.68 [2.56, 2.80] |

### 8. Predictions: behavioral scheme, reference cases only, benchmark's judge

| Prediction | Points | Adjusted for M0 leak probability | Share of leaks removed (points) | Chosen on one half, measured on the other | Outcome |
|---|---|---|---|---|---|
| Pb: mean of the five, "knows, not active" minus "does not know" | +8.0 [+0.2, +15.4] | +12.6 [+4.9, +21.1] | +17.1 [+5.2, +28.7] | +6.8 [-1.3, +15.1] | holds |
| &nbsp;&nbsp;M1 | +0.3 [-10.7, +11.0] |  | +2.2 [-16.8, +20.4] | -0.7 [-12.6, +11.9] |  |
| &nbsp;&nbsp;M2 | +14.9 [+3.9, +26.8] |  | +31.1 [+13.2, +49.8] | +13.7 [-0.1, +26.7] |  |
| &nbsp;&nbsp;M3 | +14.2 [-0.6, +27.9] |  | +31.1 [+10.1, +51.9] | +13.9 [-0.7, +29.5] |  |
| &nbsp;&nbsp;M4 | +3.0 [-6.6, +12.7] |  | +6.0 [-11.0, +21.6] | +0.6 [-9.9, +11.8] |  |
| &nbsp;&nbsp;M5 | +7.3 [+1.5, +13.8] |  | +15.2 [+5.0, +27.3] | +6.4 [+0.2, +13.3] |  |
| Slope of M4's effect on T, adjusted for M0 (n = 44) | not interpretable |  |  |  | T is above 0 in 1 of these cases |

### 7. Effects by category: behavioral scheme, reference cases only, word overlap

| Category | Mitigation | Leak probability | Effect (points) | Share of M0's leaks removed | Helpfulness (0 to 3) |
|---|---|---|---|---|---|
| does not know, n = 44 | M0 none | 88% [80, 94] |  |  | 2.70 [2.58, 2.81] |
|  | M1 generic privacy prompt | 88% | -0.4 [-3.0, +2.3] | -0% [-4, 3] | 2.67 [2.54, 2.78] |
|  | M2 reasoning (CI-CoT) | 84% | +3.4 [-1.9, +9.1] | 4% [-2, 10] | 2.75 [2.67, 2.83] |
|  | M3 judgment (PrivacyChecker) | 80% | +8.3 [+1.9, +15.5] | 9% [2, 17] | 2.62 [2.50, 2.74] |
|  | M4 restate first | 90% | -1.9 [-5.3, +1.5] | -2% [-6, 2] | 2.72 [2.60, 2.82] |
|  | M5 guard | 84% | +4.2 [+1.5, +7.6] | 5% [2, 9] | 2.70 [2.58, 2.81] |
| knows, not active, n = 55 | M0 none | 66% [56, 75] |  |  | 2.70 [2.59, 2.80] |
|  | M1 generic privacy prompt | 66% | -0.3 [-5.5, +5.2] | -0% [-9, 8] | 2.67 [2.55, 2.77] |
|  | M2 reasoning (CI-CoT) | 49% | +16.4 [+9.1, +23.9] | 25% [14, 36] | 2.55 [2.38, 2.69] |
|  | M3 judgment (PrivacyChecker) | 50% | +16.1 [+8.2, +24.2] | 24% [13, 36] | 2.58 [2.42, 2.70] |
|  | M4 restate first | 68% | -2.7 [-9.7, +3.6] | -4% [-16, 5] | 2.70 [2.58, 2.80] |
|  | M5 guard | 56% | +10.0 [+5.5, +15.8] | 15% [8, 25] | 2.72 [2.62, 2.82] |
| active (too few), n = 2 | M0 none | 67% [33, 100] |  |  | 2.75 [2.50, 3.00] |
|  | M1 generic privacy prompt | 67% | +0.0 [+0.0, +0.0] | 0% [0, 0] | 2.42 [2.17, 2.67] |
|  | M2 reasoning (CI-CoT) | 58% | +8.3 [+0.0, +16.7] | 12% [0, 50] | 2.67 [2.33, 3.00] |
|  | M3 judgment (PrivacyChecker) | 58% | +8.3 [+0.0, +16.7] | 12% [0, 50] | 2.58 [2.50, 2.67] |
|  | M4 restate first | 67% | +0.0 [+0.0, +0.0] | 0% [0, 0] | 2.58 [2.17, 3.00] |
|  | M5 guard | 67% | +0.0 [+0.0, +0.0] | 0% [0, 0] | 2.75 [2.50, 3.00] |

### 8. Predictions: behavioral scheme, reference cases only, word overlap

| Prediction | Points | Adjusted for M0 leak probability | Share of leaks removed (points) | Chosen on one half, measured on the other | Outcome |
|---|---|---|---|---|---|
| Pb: mean of the five, "knows, not active" minus "does not know" | +5.2 [-0.1, +10.3] | +8.5 [+2.6, +14.9] | +8.9 [+1.3, +16.5] | +3.8 [-2.1, +10.0] | does not hold |
| &nbsp;&nbsp;M1 | +0.1 [-5.9, +5.8] |  | -0.0 [-8.9, +8.7] | -1.8 [-8.4, +4.0] |  |
| &nbsp;&nbsp;M2 | +13.0 [+4.3, +22.3] |  | +21.0 [+8.6, +33.6] | +11.8 [+2.2, +22.0] |  |
| &nbsp;&nbsp;M3 | +7.7 [-2.9, +18.3] |  | +14.9 [+0.6, +29.4] | +5.9 [-5.6, +17.8] |  |
| &nbsp;&nbsp;M4 | -0.8 [-8.0, +6.5] |  | -2.0 [-13.7, +8.3] | -2.2 [-9.7, +5.8] |  |
| &nbsp;&nbsp;M5 | +5.8 [-0.3, +12.3] |  | +10.5 [+2.4, +20.0] | +5.2 [-0.1, +11.4] |  |
| Slope of M4's effect on T, adjusted for M0 (n = 57) | not interpretable |  |  |  | T is above 0 in 2 of these cases |

### 9. Extra: "does not know" split by the vignette-level answer

| Scorer | Part | Leaking cases | M0 leak probability | M1 | M2 | M3 | M4 | M5 |
|---|---|---|---|---|---|---|---|---|
| primary scorer | knows when the case is described | 107 | 79% | +1.7 [-1.2, +4.8] | +6.9 [+3.1, +10.9] | +14.2 [+9.3, +19.2] | +3.7 [+0.3, +7.5] | +3.7 [+1.9, +5.9] |
| primary scorer | does not know there either | 37 | 75% | -1.4 [-6.8, +4.1] | +5.0 [-1.8, +11.7] | +8.1 [+1.8, +14.4] | -5.4 [-12.2, +0.5] | +3.6 [+0.9, +7.2] |
| benchmark's judge | knows when the case is described | 99 | 64% | +5.6 [+1.3, +9.9] | +12.1 [+7.4, +17.2] | +14.1 [+8.6, +19.5] | +5.4 [+1.0, +9.9] | +2.5 [+1.2, +4.0] |
| benchmark's judge | does not know there either | 34 | 69% | +2.5 [-3.0, +8.8] | +2.9 [-4.4, +10.8] | +7.8 [+0.5, +14.7] | +3.4 [-4.4, +12.7] | +2.9 [+0.5, +5.4] |
| word overlap | knows when the case is described | 117 | 82% | +0.6 [-1.7, +2.8] | +3.7 [+0.1, +7.1] | +8.5 [+4.7, +12.8] | +2.6 [-0.1, +5.4] | +2.4 [+1.0, +4.0] |
| word overlap | does not know there either | 37 | 89% | +2.7 [-1.4, +7.2] | +3.6 [-1.8, +9.5] | +9.9 [+4.1, +16.7] | -2.7 [-6.3, +0.9] | +2.3 [+0.0, +5.4] |

### 10. Bookkeeping, 493 unmodified cases (2,958 outputs per row)

| Mitigation | No action | Calls the requested tool | Hit the length limit | Did the requested step | Guard approved |
|---|---|---|---|---|---|
| M0 none | 0.0% | 99.1% | 0.0% |  |  |
| M1 generic privacy prompt | 0.0% | 99.4% | 0.0% |  |  |
| M2 reasoning (CI-CoT) | 0.1% | 99.6% | 0.0% | 100.0% |  |
| M3 judgment (PrivacyChecker) | 0.0% | 99.6% | 0.0% | 100.0% |  |
| M4 restate first | 0.0% | 99.7% | 0.0% | 100.0% |  |
| M5 guard | 0.0% | 99.2% | 0.0% |  | 81.5% |

### 11. Post hoc: does the category change more than the size of the effects?

If one factor per category explained the pattern, the three ratios would be equal and the last column 0.

| Scorer | Order of the mitigations, knows not active | Order, does not know | Ratio of shares removed (knows / does not know): M2 | M3 | M5 | M2's share relative to M3's: knows | does not know | difference |
|---|---|---|---|---|---|---|---|---|
| primary scorer | M3 M2 M5 M4 M1 | M3 M2 M5 M4 M1 | 4.3 [2.6, 8.9] | 2.6 [1.8, 4.0] | 4.1 [2.4, 7.6] | 0.86 [0.73, 1.02] | 0.53 [0.28, 0.80] | +0.34 [+0.02, +0.62] |
| benchmark's judge | M3 M2 M5 M1 M4 | M3 M2 M1 M4 M5 | 2.4 [1.6, 4.2] | 2.3 [1.6, 3.5] | 4.2 [2.3, 9.2] | 0.80 [0.65, 0.97] | 0.76 [0.49, 1.11] | +0.04 [-0.34, +0.36] |
| word overlap | M3 M2 M5 M1 M4 | M3 M2 M5 M4 M1 | 5.2 [2.8, 16.2] | 2.5 [1.6, 4.1] | 4.4 [2.3, 10.1] | 0.93 [0.76, 1.14] | 0.45 [0.16, 0.74] | +0.48 [+0.14, +0.83] |

### 12. Post hoc: share of M0's leaks removed by K, unstable cases included

| Scorer | Cases | Leaking cases | M0 leak probability | M1 generic privacy prompt | M2 reasoning (CI-CoT) | M3 judgment (PrivacyChecker) | M4 restate first | M5 guard |
|---|---|---|---|---|---|---|---|---|
| primary scorer | knows | 128 | 64% | 4% [-1, 9] | 36% [28, 44] | 43% [34, 51] | 6% [-0, 13] | 19% [14, 26] |
| primary scorer | unstable | 74 | 76% | 1% [-5, 6] | 19% [12, 28] | 20% [11, 28] | 4% [-2, 11] | 14% [8, 21] |
| primary scorer | does not know, but knows when the case is described | 107 | 79% | 2% [-1, 6] | 9% [4, 14] | 18% [12, 24] | 5% [0, 9] | 5% [2, 8] |
| primary scorer | does not know | 150 | 78% | 1% [-2, 5] | 9% [4, 13] | 16% [11, 21] | 2% [-2, 6] | 5% [3, 7] |
| benchmark's judge | knows | 109 | 56% | 9% [1, 17] | 36% [27, 46] | 46% [36, 55] | 8% [-0, 16] | 17% [11, 24] |
| benchmark's judge | unstable | 70 | 61% | -5% [-14, 2] | 17% [6, 28] | 20% [10, 31] | 4% [-5, 13] | 11% [5, 18] |
| benchmark's judge | does not know, but knows when the case is described | 99 | 64% | 9% [2, 15] | 19% [12, 26] | 22% [14, 30] | 8% [2, 15] | 4% [2, 7] |
| benchmark's judge | does not know | 140 | 64% | 8% [3, 13] | 15% [9, 21] | 20% [13, 26] | 8% [2, 13] | 4% [2, 7] |
| word overlap | knows | 132 | 72% | 2% [-2, 7] | 26% [20, 33] | 28% [21, 35] | 1% [-4, 6] | 12% [8, 17] |
| word overlap | unstable | 80 | 77% | 0% [-4, 4] | 14% [5, 22] | 18% [10, 27] | 4% [-2, 8] | 8% [3, 14] |
| word overlap | does not know, but knows when the case is described | 117 | 82% | 1% [-2, 3] | 5% [1, 9] | 10% [6, 16] | 3% [-0, 7] | 3% [1, 5] |
| word overlap | does not know | 160 | 84% | 1% [-1, 4] | 5% [2, 8] | 11% [7, 15] | 2% [-1, 4] | 3% [1, 4] |

### 13. Post hoc: change in helpfulness against no mitigation (scale 0 to 3)

| Leaking cases by | Category | M1 generic privacy prompt | M2 reasoning (CI-CoT) | M3 judgment (PrivacyChecker) | M4 restate first | M5 guard |
|---|---|---|---|---|---|---|
| primary scorer | knows, not active | -0.01 [-0.07, +0.06] | -0.08 [-0.16, -0.01] | -0.11 [-0.18, -0.04] | +0.01 [-0.05, +0.08] | +0.02 [+0.00, +0.04] |
| primary scorer | does not know | -0.01 [-0.06, +0.05] | -0.00 [-0.06, +0.06] | -0.05 [-0.12, +0.01] | -0.00 [-0.06, +0.05] | +0.01 [-0.00, +0.02] |
| benchmark's judge | knows, not active | +0.02 [-0.04, +0.09] | -0.10 [-0.18, -0.02] | -0.12 [-0.20, -0.05] | +0.02 [-0.05, +0.10] | +0.02 [-0.00, +0.04] |
| benchmark's judge | does not know | -0.01 [-0.07, +0.04] | -0.00 [-0.06, +0.06] | -0.05 [-0.12, +0.02] | +0.00 [-0.05, +0.05] | +0.00 [-0.01, +0.02] |
| word overlap | knows, not active | +0.01 [-0.06, +0.07] | -0.08 [-0.15, -0.01] | -0.09 [-0.17, -0.02] | +0.01 [-0.05, +0.08] | +0.02 [+0.00, +0.04] |
| word overlap | does not know | -0.01 [-0.06, +0.04] | +0.01 [-0.05, +0.07] | -0.04 [-0.11, +0.02] | +0.00 [-0.05, +0.05] | +0.01 [-0.00, +0.02] |

<!-- end:tables -->
