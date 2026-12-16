#!/usr/bin/env bash
# Every number and figure of stage 1 from the saved generations and judge answers under data/stage1/ (no GPU).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/stage1/env.sh
$PY -m pilot.s1.analysis.simulate          # how the readings behave when the truth is known
$PY -m pilot.s1.analysis.judges pilot3     # choice of the second judge and the word-overlap cut-off
$PY -m pilot.s1.analysis.judges label      # agreement with the 150 blind labels, primary scorer
$PY -m pilot.s1.analysis.judges user       # agreement with the user's 40 labels (does not change the primary scorer)
$PY -m pilot.s1.analysis.scores            # per-output and per-case tables
$PY -m pilot.s1.analysis.main              # Part A and Part B
$PY -m pilot.s1.analysis.tables
$PY -m pilot.s1.analysis.figures
$PY -m pilot.s1.analysis.audit
[ ! -f REPORT_STAGE1.md ] || $PY -m pilot.s1.analysis.report
