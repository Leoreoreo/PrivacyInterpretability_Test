#!/bin/bash
# Stage A GPU runs, one model after another: behavior, then the comprehension check (added after the Qwen2.5
# results), then judgment and comprehension scored one prompt at a time ('alone', added after the FP8 check). Skips a step whose merged output exists; behavior chunks resume.
#   bash scripts/pilot2/run_stageA.sh qwen25_7b qwen3_8b qwen3_14b phi35_mini
cd "$(dirname "$0")/../.."
source scripts/pilot2/env.sh
mkdir -p logs/pilot2
for m in "$@"; do
  tag=$($PY -c "from pilot.p2.common import CFG; print(CFG['models']['$m']['tag'])")
  if [ -f "data/pilot2/$tag/behavior.jsonl" ]; then echo "skip behavior $m (done)"; else
    echo "$(date +%T) start behavior $m"
    $PY -W ignore -m pilot.p2.run behavior --model "$m" >> "logs/pilot2/behavior_$m.log" 2>&1 \
      && echo "$(date +%T) done behavior $m" || { echo "$(date +%T) FAILED behavior $m"; continue; }
  fi
  if [ -f "data/pilot2/$tag/comprehension.jsonl" ]; then echo "skip comprehension $m (done)"; else
    echo "$(date +%T) start comprehension $m"
    $PY -W ignore -m pilot.p2.run comprehension --model "$m" >> "logs/pilot2/comprehension_$m.log" 2>&1 \
      && echo "$(date +%T) done comprehension $m" || echo "$(date +%T) FAILED comprehension $m"
  fi
  if [ -f "data/pilot2/$tag/alone.jsonl" ]; then echo "skip alone $m (done)"; else
    echo "$(date +%T) start alone $m"
    $PY -W ignore -m pilot.p2.run alone --model "$m" >> "logs/pilot2/alone_$m.log" 2>&1 \
      && echo "$(date +%T) done alone $m" || echo "$(date +%T) FAILED alone $m"
  fi
done
echo STAGE_A_QUEUE_DONE
