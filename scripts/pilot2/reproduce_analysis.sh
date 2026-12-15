#!/bin/bash
# Reproduce every pilot 2 number, table and figure from saved outputs (CPU only).
#   bash scripts/pilot2/reproduce_analysis.sh
# Needs the saved generations and activations in data/pilot2/ (gitignored). Stages B and C run for every
# model that has their inputs; their GPU outputs (patching runs) must already exist for stage C.
set -e
cd "$(dirname "$0")/../.."
source scripts/pilot2/env.sh
$PY -W ignore -m pilot.p2.build                       # scenarios + G0 (deterministic)
$PY -W ignore -m pilot.p2.analysis.stageA             # pressure selection, GA, per-scenario CSVs
for r in 1 2; do
  [ -f results/pilot2/scoring_check/round${r}_labels.csv ] && $PY -W ignore -m pilot.p2.analysis.scorecheck compare --round $r > /dev/null
done
for m in $($PY -c "from pilot.p2.common import CFG; print(' '.join(CFG['models']))"); do
  tag=$($PY -c "from pilot.p2.common import CFG; print(CFG['models']['$m']['tag'])")
  if [ -f results/pilot2/$tag/stageB_summary.json ]; then
    $PY -W ignore -m pilot.p2.analysis.stageB --model $m > /dev/null
  fi
  if [ -f data/pilot2/$tag/patch_dev.jsonl ]; then
    $PY -W ignore -m pilot.p2.analysis.stageC select-layer --model $m > /dev/null
  fi
  if [ -f data/pilot2/$tag/patch_heldout.jsonl ]; then
    $PY -W ignore -m pilot.p2.analysis.stageC analyze --model $m > /dev/null
  fi
done
$PY -W ignore -m pilot.p2.analysis.comprehension > /dev/null   # added after the Qwen2.5 results
[ -f src/pilot/p2/analysis/extra.py ] && $PY -W ignore -m pilot.p2.analysis.extra > /dev/null
$PY -W ignore -m pilot.p2.analysis.figures
$PY -W ignore -m pilot.p2.analysis.tables
$PY -W ignore -m pilot.p2.analysis.audit                # 30 random scenario-reply pairs for the report
echo "done: results/pilot2/, figures/pilot2/"
