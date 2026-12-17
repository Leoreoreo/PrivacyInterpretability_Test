#!/usr/bin/env bash
# Every number and figure of the categorize step from saved outputs (no GPU): the M0 outputs, the judge's answers
# and the activations under data/categorize/ (outside git), and Stage 1's scores for step 5.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/stage1/env.sh
$PY -m pilot.categorize.split_m0         # M0 outputs and M0 leak scores only
$PY -m pilot.categorize.build            # prompts of steps 1 and 3, with the one-sentence check
$PY -m pilot.categorize.know             # step 1: K
$PY -m pilot.categorize.thoughts agree   # step 2: judge and keyword rule against the 100 blind labels
$PY -m pilot.categorize.thoughts table   # step 2: T
$PY -m pilot.categorize.score            # steps 3 and 4: N and the gates
$PY -m pilot.categorize.diagnose         # why G2 failed (changes no gate)
$PY -m pilot.categorize.categories       # both schemes
$PY -m pilot.categorize.power            # detectable difference, from M0 and the categories only
$PY -m pilot.categorize.step5            # the only script that opens mitigation results
$PY -m pilot.categorize.posthoc          # written after reading step 5; changes no reading
$PY -m pilot.categorize.tables
$PY -m pilot.categorize.figures
[ ! -f REPORT_CATEGORIZE.md ] || [ ! -f src/pilot/categorize/report.py ] || $PY -m pilot.categorize.report
