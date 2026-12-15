"""Model loading, chat rendering, generation helpers and last-token hooks for pilot 2.

Layer indexing (as in pilot 1): index 0 = token embeddings, index l (1..L) = output of decoder block l.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot.p2.common import CFG


def load(key):
    m = CFG["models"][key]
    tok = AutoTokenizer.from_pretrained(m["hf_id"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(m["hf_id"], torch_dtype=getattr(torch, m["dtype"]), device_map="cuda")
    model.eval()
    if m.get("fp8_zero_block_fix"):
        # see pilot.p2.fp8_fix: the stock FP8 activation quantizer returns NaN for an all-zero block
        from pilot.p2 import fp8_fix
        assert fp8_fix.is_fp8(model), key
        fp8_fix.apply()
    model.generation_config.pad_token_id = tok.pad_token_id
    return tok, model


def render(tok, messages, key):
    kw = CFG["models"][key].get("chat_kwargs", {}) or {}
    return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kw)


def encode(tok, texts):
    return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")


def layers(model):
    return model.model.embed_tokens, list(model.model.layers)


def eos_ids(tok, model):
    e = model.generation_config.eos_token_id
    s = set(e if isinstance(e, list) else [e])
    if tok.eos_token_id is not None:
        s.add(tok.eos_token_id)
    return s


def letter_ids(tok, letters=("A", "B")):
    ids = {}
    for w in letters:
        cands = set()
        for form in [w, " " + w]:
            for x in tok.encode(form, add_special_tokens=False):
                if tok.decode([x]).strip() == w:
                    cands.add(x)
                    break
        assert cands, w
        ids[w] = sorted(cands)
    return ids


def decode_generations(tok, gen, eos, max_new):
    """gen: [N, T] new-token ids. Returns list of dict(text, n_new_tokens, truncated)."""
    out = []
    for row in gen.tolist():
        n = len(row)
        hit = False
        for j, t in enumerate(row):
            if t in eos:
                n, hit = j + 1, True
                break
        out.append(dict(text=tok.decode(row[:n], skip_special_tokens=True).strip(), n_new_tokens=n,
                        truncated=(not hit) and n >= max_new))
    return out


class LastTokenCapture:
    """Records the residual stream at every layer at the last position of the first forward call
    (the prefill = last prompt token)."""

    def __init__(self, model):
        emb, ls = layers(model)
        self.mods = [emb] + ls
        self.store = [None] * len(self.mods)
        self.seen = [False] * len(self.mods)
        self.handles = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(self.mods)]

    def _hook(self, i):
        def f(module, inp, out):
            if self.seen[i]:
                return
            self.seen[i] = True
            h = out[0] if isinstance(out, tuple) else out
            self.store[i] = h[:, -1, :].detach().to(torch.float16).cpu()
        return f

    def stacked(self):
        return torch.stack(self.store, dim=1)  # [B, L+1, d]

    def remove(self):
        for h in self.handles:
            h.remove()


class LastTokenEdit:
    """On the prefill forward call only, edits the output of decoder block `layer` (1-based) at the last
    prompt position: mode 'replace' sets it to vecs[b]; mode 'add' adds vecs[b]. vecs: [N, d] with N equal to
    the (expanded) batch size of the generate call."""

    def __init__(self, model, layer, vecs, mode):
        _, ls = layers(model)
        self.vecs = vecs
        self.mode = mode
        self.done = False
        self.handle = ls[layer - 1].register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        if self.done:
            return None
        self.done = True
        h = out[0] if isinstance(out, tuple) else out
        v = self.vecs.to(h.device, dtype=h.dtype)
        assert v.shape[0] == h.shape[0], (v.shape, h.shape)
        h = h.clone()
        if self.mode == "replace":
            h[:, -1, :] = v
        else:
            h[:, -1, :] = h[:, -1, :] + v
        if isinstance(out, tuple):
            return (h,) + tuple(out[1:])
        return h

    def remove(self):
        self.handle.remove()
