# Stage 1 uses pilot 3's environments unchanged ($PY for analysis, $VLLM for generation and judging).
source "$(dirname "${BASH_SOURCE[0]}")/../pilot3/env.sh"
export OMP_NUM_THREADS=4
