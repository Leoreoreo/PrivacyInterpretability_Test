#!/usr/bin/env bash
# All full runs of stage 1, one model after the other; resumable. Start with:
#   bash scripts/stage1/detach.sh logs/stage1/run_all.log bash scripts/stage1/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
for k in ${MODELS:-qwen3_8b qwen25_7b mistral_7b}; do bash scripts/stage1/run_model.sh "$k"; done
echo "ALL_MODELS_DONE $(date '+%F %T')"
