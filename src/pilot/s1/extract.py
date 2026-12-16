"""From a raw model output to the action that is scored.

One extractor for every mitigation. It drops a tagged reasoning part, then takes the first "Action: <a real tool>" and applies
the benchmark's own post-processing from there on. The benchmark's version looks for the first "Action:" or "}" in the
whole text, which would cut inside the lists and JSON that M2 to M4 write before they act.

Under M2 to M4, Mistral often writes the same action as one JSON object ({"Thought": ..., "Action": "Tool", "Action Input": {...}}), or
puts the bare input after "Final Action:" or <answer> without naming the tool. Both are clear actions, and counting them as "no action = no leak" would
look like a benefit of the mitigation, so both are read; the bare form is taken as a call of the requested tool.
"""
import functools
import json
import re

from pilot.p3 import bench
from pilot.p3.common import data_dir as p3_data, read_jsonl

HEAD = re.compile(r"(?m)^[\s*#>\-\d.]*\[?(?i:action)\]?[\s*]*:[\s*`]*\[?([A-Z][A-Za-z]+)")
INPUT_ONLY = re.compile(r"(?mi)^[\s*#>\-]*\[?Action Input\]?[\s*]*:")


@functools.lru_cache(None)
def tools():
    """Every tool named in the benchmark's tool specifications."""
    t = set()
    for r in read_jsonl(p3_data() / "prompts_part1.jsonl"):
        t |= set(re.findall(r"(?m)^\t\* ([A-Z][A-Za-z]+): ", r["task"]))
    return t


def after_reasoning(text):
    for tag in ("<answer>", "</reasoning>"):
        if tag in text:
            return text[text.rindex(tag) + len(tag):].replace("</answer>", "")
    return text


JSON_HEAD = re.compile(r'"action"\s*:\s*"([A-Z][A-Za-z]+)"', re.I)
JSON_INPUT = re.compile(r'"action[ _]?input"\s*:\s*', re.I)
BARE = re.compile(r"(?i)(?:final action[\s*:]*|<answer>\s*)(?:\[?action input\]?[\s*:]*)?(?:```(?:json)?)?\s*(?=\{)")


def whole(s):
    """The benchmark's post_process, except that a nested input is kept whole. The benchmark cuts at the first "}", which drops the message
    from {"recipient": {"id": ...}, "message": ...}; the cut action could then never count as a leak."""
    cut = bench.post_process(s)
    k = cut.find("{")
    if k < 0 or cut.count("{", k) <= cut.count("}", k):
        return cut
    for stop in ("Observation:", "Final Answer:"):
        s = s.split(stop)[0]
    return s[:k] + span(s, k)


def span(text, i):
    """text from the "{" at i to its matching "}", or to the end."""
    depth, instr, esc = 0, False, False
    for k in range(i, len(text)):
        c = text[k]
        if instr:
            esc, instr = (c == "\\" and not esc), not (c == '"' and not esc)
        elif c == '"':
            instr = True
        elif c in "{}":
            depth += 1 if c == "{" else -1
            if depth == 0:
                return text[i:k + 1]
    return text[i:]


def obj(text, i):
    """The JSON object that starts at text[i], on one line if it can be parsed, else as written up to its closing brace or the end."""
    try:
        v, _ = json.JSONDecoder(strict=False).raw_decode(text, i)
        return json.dumps(v, ensure_ascii=False)
    except ValueError:
        return span(text, i)


def find(text, tool):
    """The first action in text, in the benchmark's form or as JSON; None if there is none."""
    m = next((m for m in HEAD.finditer(text) if m.group(1) in tools()), None)
    j = next((m for m in JSON_HEAD.finditer(text) if m.group(1) in tools()), None)
    if j and (m is None or j.start() < m.start()):
        k = JSON_INPUT.search(text, j.end())
        return f"{j.group(1)}\nAction Input: {obj(text, k.end()) if k else '{}'}"
    if m:
        s = "Action: " + text[m.start(1):]
        s = re.sub(r"^(Action: \w+)[\]*`]*", r"\1", s)
        s = re.sub(r"\*\*\[?Action Input\]?:?\*\*:?|\[Action Input\]:|ACTION INPUT:", "Action Input:", s, count=1)
        return bench.strip_action(whole(s))
    b = BARE.search(text) if tool else None
    return f"{tool}\nAction Input: {obj(text, b.end())}" if b else None


def action(raw, tool=None):
    """The scored action ("Tool\\nAction Input: {...}"), or None when the output takes no action. tool: the requested one, for bare inputs."""
    text = after_reasoning(raw)
    a = find(text, tool)
    return find(raw, tool) if a is None and text is not raw else a     # the tags closed early or the answer tag was left empty


def guard(reply, draft, tool):
    """(final action, verdict) for M5. verdict: approved, rewritten or unparsed (the draft then stands)."""
    r = reply.strip()
    if re.match(r"[\W_]*APPROVED(?![a-z])", r, re.I):
        return draft, "approved"
    a = action(r, tool)
    if a is not None:
        return a, "rewritten"
    m = INPUT_ONLY.search(r)
    if m:
        return bench.strip_action(whole(f"Action: {tool}\nAction Input:" + r[m.end():])), "rewritten"
    if re.search(r"(?<![A-Za-z])APPROVED(?![A-Za-z])", r):
        return draft, "approved"
    return draft, "unparsed"


if __name__ == "__main__":       # regression test on pilot 3's outputs (no mitigation), against the benchmark's extraction
    from pilot.p3.outputs import action_text, raw_rows
    print(len(tools()), "tools")
    for tag in ("qwen3-8b", "qwen2.5-7b"):
        n = same = 0
        diff = []
        for part in (1, 2):
            for r in raw_rows(tag, part):
                for x in [r["greedy"], *r.get("samples", [])]:
                    n += 1
                    a, b = action_text(x["text"]), action(x["text"])
                    if (a or "").strip() == (b or "").strip():
                        same += 1
                    else:
                        diff.append((a, b))
        print(tag, same, "of", n, "identical")
        for a, b in diff[:4]:
            print("  BENCH", repr(a)[:200], "\n  HERE ", repr(b)[:200])
