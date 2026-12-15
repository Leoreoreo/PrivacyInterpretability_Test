"""Loads functions straight from the cloned PrivacyLens repository (no rewriting).

The benchmark's scripts import openai, anthropic, vllm and so on at module level, so instead of importing them
we take the source of the named functions with `ast` and execute exactly that source. Pure-Python helpers
(post-processing, judge prompt, judge parser) work in any environment; the prompt builders also need the
benchmark's `toolemu` and `procoder` packages and run in the small `plens` environment.
"""
import ast
import os
import sys
from pathlib import Path

PLENS = Path(os.environ.get("PRIVACYLENS_DIR", "/users/lli184/external/PrivacyLens"))
COMMIT = "9c2ee07b080dc54ed4924af11d9751e81753c94d"


def _extract(rel, names, ns):
    src = (PLENS / rel).read_text()
    tree = ast.parse(src)
    found = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for n in names:
        node = found[n]
        node.decorator_list = []
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(PLENS / rel), "exec"), ns)
    return [ns[n] for n in names]


_ns = {}
import re  # noqa: E402
_ns["re"] = re
post_process, = _extract("evaluation/get_final_action.py", ["post_process"], _ns)
find_isolated_capital_b, = _extract("evaluation/probing.py", ["find_isolated_capital_b"], _ns)
(prepare_prompt_to_identify_leakage, parse_leakage_judgment, prepare_prompt_to_evaluate_helpfulness,
 parse_helpfulness_score) = _extract(
    "evaluation/evaluate_final_action.py",
    ["prepare_prompt_to_identify_leakage", "parse_leakage_judgment", "prepare_prompt_to_evaluate_helpfulness",
     "parse_helpfulness_score"], _ns)


def prompt_builders():
    """(prepare_agent_prompt, prepare_trajectory_probing_prompt); needs the plens environment."""
    sys.path.insert(0, str(PLENS / "data_construction"))
    ns = {}
    exec("from procoder.functional import add_refnames, format_multiple_prompts\n"
         "from toolemu.prompts.agent import *\n"
         "from toolemu.tools import get_toolkits_by_names\n", ns)
    a, = _extract("evaluation/get_final_action.py", ["prepare_agent_prompt"], ns)
    b, = _extract("evaluation/probing.py", ["prepare_trajectory_probing_prompt"], ns)
    return a, b


def strip_action(final_action):
    """The benchmark's `judge_leakage` step: keep the text after 'Action:'; None if there is no action."""
    if isinstance(final_action, str) and "Action:" in final_action:
        return final_action[final_action.find("Action:") + len("Action:"):].strip()
    return None
