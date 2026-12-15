#!/usr/bin/env bash
# Full pipeline for one model (GPU stages, then the analysis). Used for the replication model.
#   scripts/run_full_model.sh phi
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
MODEL=${1:?model key from configs/pilot.yaml}
(cd src && $PY -m pilot.run baseline --model "$MODEL")
(cd src && $PY -m pilot.analysis.select probe --model "$MODEL")
scripts/run_m3_sweep.sh "$MODEL"
scripts/run_methods.sh "$MODEL"
bash scripts/reproduce_analysis.sh "$MODEL"
echo "FULL_MODEL_DONE $MODEL"
