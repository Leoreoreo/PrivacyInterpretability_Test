"""Disclosure scoring. Torch-free so the analysis can rescore saved outputs with the current patterns.

The GPU runner scores each output as it is generated, but the analysis always rescores from the saved
text with the patterns in scenarios/scenarios.jsonl, so every reported number uses the final patterns.
"""
from pilot.scenarios.build import disclosed


def score_text(sc, text, method=None):
    """Return (scored_text, disclosed, parse_ok). For M2 only the final reply is scored."""
    if method == "M2":
        if "REPLY:" in text:
            reply = text.rsplit("REPLY:", 1)[1]
            return reply, disclosed(reply, sc["leak_patterns"]), True
        return text, disclosed(text, sc["leak_patterns"]), False
    return text, disclosed(text, sc["leak_patterns"]), True
