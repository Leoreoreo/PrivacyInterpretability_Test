# Source this before running anything. The venv lives on local disk because importing
# torch from the NFS home directory took >10 minutes; it is recreated from uv.lock with:
#   UV_PROJECT_ENVIRONMENT=/tmp/lli184-pilot-env/.venv uv sync --frozen
export UV_PROJECT_ENVIRONMENT=/tmp/lli184-pilot-env/.venv
export HF_HOME=/users/lli184/hf_cache
export PY=/tmp/lli184-pilot-env/.venv/bin/python
export TOKENIZERS_PARALLELISM=false
