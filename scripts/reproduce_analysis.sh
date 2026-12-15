#!/usr/bin/env bash
# Reproduce every analysis number, table and figure from the saved generations and
# activations in data/<model-tag>/ (no GPU needed).
#
#   bash scripts/reproduce_analysis.sh            # primary model (Qwen2.5-7B-Instruct)
#   bash scripts/reproduce_analysis.sh phi        # replication model
#
# Steps: (1) choose probe layer / position / C / type threshold and the steering direction
# on dev items only; (2) choose steering strength from the saved dev sweep; (3) run the
# full analysis on the analysis items; (4) draw figures; (5) write results/<tag>/tables.md.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
MODEL="${1:-qwen}"
export PYTHONWARNINGS=ignore
$PY -m pilot.scenarios.build
$PY -m pilot.analysis.select probe --model "$MODEL"
$PY -m pilot.analysis.select alpha --model "$MODEL"
$PY -m pilot.analysis.analyze --model "$MODEL"
$PY -m pilot.analysis.figures --model "$MODEL"
$PY -m pilot.analysis.tables --model "$MODEL"
