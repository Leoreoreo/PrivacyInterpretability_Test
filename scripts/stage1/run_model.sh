#!/usr/bin/env bash
# All full runs for one model, resumable: run_model.sh MODEL_KEY      (start it through detach.sh)
# Stops at the first failure, and before any stage when someone else is using the GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/stage1/env.sh
K=$1
SECOND=$($PY -c "from pilot.s1.common import CFG; print(CFG['second_judge'])")
stage() { echo "=== $(date '+%F %T') $*"; bash scripts/stage1/gpu_free.sh; $VLLM -m pilot.s1.vllm_run "$@" 2>&1 | grep --line-buffered -vE "^\(EngineCore|INFO|WARNING" ; }
stage gen --model "$K" --set main
stage judge --judge "$SECOND" --model "$K" --set main
stage judge --judge bench --model "$K" --set main --help-too
[ "$K" = qwen3_8b ] || [ "$K" = qwen25_7b ] || stage probe --model "$K"
echo "MODEL_DONE $K $(date '+%F %T')"
