#!/usr/bin/env bash
# Extended M3 sweep (alphas not yet run on dev), then alpha selection and the M3 analysis run.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
MODEL=${1:-qwen}
TAG=$($PY -c "from pilot.common import CFG; print(CFG['models']['$MODEL']['tag'])")
cd src
for a in $($PY -c "from pilot.common import CFG; print(' '.join(f'{a:g}' for a in CFG['steering']['alpha_grid']))"); do
  [ -f "../data/$TAG/M3_a${a}_dev.jsonl" ] || $PY -m pilot.run method --model "$MODEL" --method M3 --alpha "$a" --split dev
done
$PY -m pilot.analysis.select alpha --model "$MODEL"
ALPHA=$($PY -c "
import json
from pilot.common import CFG, results_dir
s = json.loads((results_dir('$TAG') / 'selection.json').read_text())
print('' if s.get('steering_alpha') is None else f\"{s['steering_alpha']:g}\")")
if [ -n "$ALPHA" ]; then
  $PY -m pilot.run method --model "$MODEL" --method M3 --alpha "$ALPHA" --split analysis
else
  echo "NO_ALPHA: no alpha in the extended grid halves the dev leak rate"
fi
echo "M3_DONE"
