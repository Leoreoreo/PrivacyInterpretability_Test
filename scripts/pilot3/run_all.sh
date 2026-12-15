#!/usr/bin/env bash
# Full GPU runs of pilot 3, in order. Every step is chunked and resumes where it stopped.
#   nohup bash scripts/pilot3/run_all.sh > logs/pilot3/run_all.log 2>&1 &
set -e
cd "$(dirname "$0")/../.."
source scripts/pilot3/env.sh
mkdir -p logs/pilot3
step() { echo "== $* $(date '+%F %T')"; }
gen() { step gen "$1" part "$2"; $VLLM -m pilot.p3.vllm_run gen --model "$1" --part "$2" > "logs/pilot3/gen_$1_part$2.log" 2>&1; }
judge() { step judge "$1"; $VLLM -m pilot.p3.vllm_run judge > "logs/pilot3/judge_$1.log" 2>&1; }
capture() { step capture "$1"; $PY -m pilot.p3.capture --model "$1" > "logs/pilot3/capture_$1.log" 2>&1; }
gen qwen3_8b 1
gen qwen25_7b 1
gen qwen3_8b 2
judge first
capture qwen3_8b
gen qwen25_7b 2
capture qwen25_7b
judge second
step RUN_ALL_DONE
