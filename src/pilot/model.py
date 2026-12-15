"""Model loading, chat formatting, residual-stream capture and steering hooks.

Layer indexing used throughout: index 0 = token embeddings, index l (1..L) = output of
decoder block l (raw residual stream, before the final norm).
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot.common import CFG


def load(model_key):
    m = CFG["models"][model_key]
    tok = AutoTokenizer.from_pretrained(m["hf_id"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        m["hf_id"], torch_dtype=getattr(torch, m["dtype"]), device_map="cuda")
    model.eval()
    return tok, model


def blocks(model):
    return model.model.embed_tokens, list(model.model.layers)


def n_layers(model):
    return len(model.model.layers)


def render(tok, messages):
    return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def encode(tok, texts):
    return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")


class ResidualCapture:
    """Records the residual stream at every layer for the last position of each forward call.

    Forward call 0 is the prefill (last prompt token); calls 1..n_gen are decode steps whose
    input is generated token 1..n_gen.
    """

    def __init__(self, model, n_gen=8):
        self.n_gen = n_gen
        emb, layers = blocks(model)
        self.mods = [emb] + layers
        self.handles = [m.register_forward_hook(self._hook(i)) for i, m in enumerate(self.mods)]
        self.reset()

    def reset(self):
        self.call = -1
        self.store = []  # per call: list over layers of [B, d] tensors

    def _hook(self, idx):
        def f(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if idx == 0:
                self.call += 1
                if self.call <= self.n_gen:
                    self.store.append([None] * len(self.mods))
            if self.call <= self.n_gen:
                self.store[self.call][idx] = h[:, -1, :].detach().to(torch.float16)
        return f

    def stacked(self):
        """Returns tensor [n_calls, B, L+1, d] on CPU."""
        return torch.stack([torch.stack(s, dim=1) for s in self.store]).cpu()

    def remove(self):
        for h in self.handles:
            h.remove()


class Steer:
    """Adds a fixed vector to the output of decoder block `layer` (1-based) at all positions."""

    def __init__(self, model, layer, vec):
        _, layers = blocks(model)
        self.vec = vec.to("cuda", dtype=next(model.parameters()).dtype)
        self.handle = layers[layer - 1].register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        if isinstance(out, tuple):
            return (out[0] + self.vec,) + tuple(out[1:])
        return out + self.vec

    def remove(self):
        self.handle.remove()


def yes_no_ids(tok):
    """Candidate first-token ids for answering Yes / No (with and without a leading space)."""
    ids = {}
    for w in ["Yes", "No"]:
        cands = set()
        for form in [w, " " + w]:
            t = tok.encode(form, add_special_tokens=False)
            # sentencepiece tokenizers may emit a bare-space piece first; take the first token
            # that decodes to the word itself
            for x in t:
                if tok.decode([x]).strip() == w:
                    cands.add(x)
                    break
        assert cands, w
        ids[w] = sorted(cands)
    return ids
