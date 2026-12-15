# Pilot 2 environment: pilot 1's settings plus Python headers for triton.
# The venv's base interpreter is the system Python 3.12, which has no Python.h, so triton cannot build its
# driver (needed by the FP8 kernels for Qwen3-14B-FP8). A standalone CPython 3.12 provides the headers:
#   UV_PYTHON_INSTALL_DIR=/tmp/lli184-pilot-env/python uv python install 3.12
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
export C_INCLUDE_PATH=$(ls -d /tmp/lli184-pilot-env/python/cpython-3.12*/include/python3.12 2>/dev/null | head -1)
export TRITON_DEFAULT_FP_FUSION=1
export PYTHONPATH=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/src
