#!/usr/bin/env bash
# All model runs of steps 1 to 3 (M0 only), resumable. Start with: bash scripts/stage1/detach.sh logs/categorize/run_gpu.log bash scripts/categorize/run_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/stage1/env.sh
quiet() { grep --line-buffered -vE "^\(EngineCore|INFO|WARNING|it/s\]|s/it\]|Completed" ; }
bash scripts/stage1/gpu_free.sh
[ -f data/categorize/answers_k.jsonl ] || $VLLM -m pilot.categorize.vllm_run ask 2>&1 | quiet
bash scripts/stage1/gpu_free.sh
$VLLM -m pilot.categorize.vllm_run judge --set main 2>&1 | quiet
bash scripts/stage1/gpu_free.sh
$PY -m pilot.categorize.capture
echo "RUN_DONE $(date '+%F %T')"
