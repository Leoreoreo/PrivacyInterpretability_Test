#!/usr/bin/env bash
# Steps 1 to 3 on 8 cases, plus the check of pilot 3's saved activations.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/stage1/env.sh
C=main231,main92,main285,main481,main36,main54,main50,main274
bash scripts/stage1/gpu_free.sh
$VLLM -m pilot.categorize.vllm_run ask --cases $C 2>&1 | grep --line-buffered -vE "^\(EngineCore|INFO|WARNING"
bash scripts/stage1/gpu_free.sh
$VLLM -m pilot.categorize.vllm_run judge --set dev 2>&1 | grep --line-buffered -vE "^\(EngineCore|INFO|WARNING"
bash scripts/stage1/gpu_free.sh
$PY -m pilot.categorize.capture --check
$PY -m pilot.categorize.capture --cases $C
echo "SMOKE_DONE $(date '+%F %T')"
