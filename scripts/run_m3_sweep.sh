#!/usr/bin/env bash
# M3 steering-strength sweep on dev items only (alpha grid from configs/pilot.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
MODEL=${1:-qwen}
ALPHAS=$($PY -c "from pilot.common import CFG; print(' '.join(f'{a:g}' for a in CFG['steering']['alpha_grid']))")
for a in $ALPHAS; do
  (cd src && $PY -m pilot.run method --model "$MODEL" --method M3 --alpha "$a" --split dev)
done
