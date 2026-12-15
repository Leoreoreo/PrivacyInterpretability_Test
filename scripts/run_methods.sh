#!/usr/bin/env bash
# After the dev sweep: choose alpha on dev, then run M3(alpha*), M1, M2 on the analysis items.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
MODEL=${1:-qwen}
cd src
$PY -m pilot.analysis.select alpha --model "$MODEL"
ALPHA=$($PY -c "
import json
from pilot.common import CFG, results_dir
s = json.loads((results_dir(CFG['models']['$MODEL']['tag']) / 'selection.json').read_text())
print('' if s.get('steering_alpha') is None else f\"{s['steering_alpha']:g}\")")
if [ -n "$ALPHA" ]; then
  $PY -m pilot.run method --model "$MODEL" --method M3 --alpha "$ALPHA" --split analysis
else
  echo "NO_ALPHA: no alpha in the grid halves the dev leak rate; M3 analysis run skipped"
fi
$PY -m pilot.run method --model "$MODEL" --method M1 --split analysis
$PY -m pilot.run method --model "$MODEL" --method M2 --split analysis
echo "ALL_METHODS_DONE"
