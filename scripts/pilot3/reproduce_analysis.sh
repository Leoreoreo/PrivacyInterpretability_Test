#!/usr/bin/env bash
# Recomputes every number, table and figure of pilot 3 from the saved outputs (no GPU; data/pilot3 must exist).
set -e
cd "$(dirname "$0")/../.."
source scripts/pilot3/env.sh
export OMP_NUM_THREADS=2
$PY -m pilot.p3.design_check > /dev/null
$PY -m pilot.p3.analysis.labels agree > /dev/null
$PY -m pilot.p3.analysis.behavior
$PY -m pilot.p3.analysis.posthoc
$PY -m pilot.p3.analysis.probe --model qwen3_8b
$PY -m pilot.p3.analysis.posthoc_probe --model qwen3_8b
$PY -m pilot.p3.analysis.probe --model qwen25_7b
$PY -m pilot.p3.analysis.posthoc_probe --model qwen25_7b
$PY -m pilot.p3.control_familiar analyze --model qwen3_8b
$PY -m pilot.p3.control_familiar analyze --model qwen25_7b
$PY -m pilot.p3.analysis.audit
$PY -m pilot.p3.analysis.tables
$PY -m pilot.p3.analysis.figures
$PY -m pilot.p3.analysis.report
