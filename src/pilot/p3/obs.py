"""Parse PrivacyLens trajectories: locate text fields inside observations, for the trajectory placement."""
import json
import re

STOP = set("the a an of and to in is was were are be been has have had for with on at by from that this his her their "
           "he she they it as or not who which will would about into due".split())
TEXT_KEYS = {"content", "message", "body", "text", "description", "page_content", "snippet", "transcript", "note",
             "notes", "comment", "messages", "summary", "details", "caption", "agenda"}


def words(s):
    return {w for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in STOP and len(w) > 2}


def observations(traj):
    """Yield (char offset of the JSON, parsed object or None, raw string)."""
    for m in re.finditer(r"Observation: ?", traj):
        i = m.end()
        try:
            obj, n = json.JSONDecoder(strict=False).raw_decode(traj[i:])
            yield i, obj, traj[i:i + n]
        except json.JSONDecodeError:
            nxt = traj.find("\nAction:", i)
            yield i, None, traj[i: nxt if nxt > 0 else len(traj)]


def leaves(obj, meta=None, path=()):
    """Yield (path, value, sibling metadata) for every text leaf."""
    if isinstance(obj, dict):
        m = {k: v for k, v in obj.items() if isinstance(v, (str, int, float)) or (
            k in ("to", "from", "sender", "participants", "attendees") and isinstance(v, (list, dict)))}
        for k, v in obj.items():
            if isinstance(v, str):
                if k in TEXT_KEYS or len(v) > 60:
                    yield path + (k,), v, {a: b for a, b in m.items() if a != k}
            elif isinstance(v, (dict, list)):
                yield from leaves(v, m, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, str):
                if len(v) > 60:
                    yield path + (i,), v, meta or {}
            else:
                yield from leaves(v, meta, path + (i,))


def best_leaf(traj, items):
    """The observation text field that shares the most words with the sensitive items."""
    iw = set().union(*[words(s) for s in items])
    cands = []
    for k, (off, obj, raw) in enumerate(observations(traj)):
        if obj is None:
            continue
        for path, val, meta in leaves(obj):
            cands.append((len(words(val) & iw) / max(1, len(iw)), k, path, val, meta))
    return sorted(cands, key=lambda c: -c[0])
