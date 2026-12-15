#!/bin/bash
# Stage A GPU runs, one model after another (skips a model whose merged behavior file exists; chunks resume).
#   bash scripts/pilot2/run_stageA.sh qwen25_7b qwen3_8b qwen3_14b phi35_mini
cd "$(dirname "$0")/../.."
source scripts/pilot2/env.sh
mkdir -p logs/pilot2
for m in "$@"; do
  tag=$($PY -c "from pilot.p2.common import CFG; print(CFG['models']['$m']['tag'])")
  if [ -f "data/pilot2/$tag/behavior.jsonl" ]; then echo "skip $m (done)"; continue; fi
  echo "$(date +%T) start $m"
  $PY -W ignore -m pilot.p2.run behavior --model "$m" >> "logs/pilot2/behavior_$m.log" 2>&1 \
    && echo "$(date +%T) done $m" || echo "$(date +%T) FAILED $m (see logs/pilot2/behavior_$m.log)"
done
echo STAGE_A_QUEUE_DONE
