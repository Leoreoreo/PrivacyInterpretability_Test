# Pilot 3 environments. Pilot 1-2's pinned environment ($PY) is unchanged and runs the transformers activation
# capture and all CPU analysis. Two extra environments live on local disk:
#   $PLENS: the benchmark's own prompt code (toolemu, procoder; Python 3.11)
#     uv venv --python 3.11 /tmp/lli184-pilot3-env/plens
#     uv pip install --python $PLENS langchain==0.0.277 pydantic==1.10.13 openai==0.28.0 anthropic==0.3.6 \
#       python-dotenv tiktoken numpy pandas joblib rouge_score fire wikipedia black nltk \
#       "git+https://github.com/dhh1995/PromptCoder.git#egg=procoder"
#   $VLLM: vLLM for sampling and judging (Python 3.12, vllm 0.35.0)
#     uv venv --python 3.12 /tmp/lli184-pilot3-env/vllm && uv pip install --python $VLLM vllm
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
export PLENS=/tmp/lli184-pilot3-env/plens/bin/python
export VLLM=/tmp/lli184-pilot3-env/vllm/bin/python
export PRIVACYLENS_DIR=/users/lli184/external/PrivacyLens
export PYTHONPATH=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/src
export PATH=/tmp/lli184-pilot3-env/vllm/bin:$PATH
# vLLM compiles small GPU kernels and needs Python.h, which the system Python lacks; headers come from
#   UV_PYTHON_INSTALL_DIR=/tmp/lli184-pilot3-env/pythons uv python install 3.12
export CPATH=/tmp/lli184-pilot3-env/pythons/cpython-3.12-linux-x86_64-gnu/include/python3.12
export PYTHONWARNINGS=ignore   # this scikit-learn version warns on every LogisticRegression(C=...)
