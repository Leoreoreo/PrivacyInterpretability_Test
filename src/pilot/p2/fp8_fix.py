"""Fix for transformers' fine-grained FP8 activation quantizer (used by Qwen3-14B-FP8).

transformers 4.57 `finegrained_fp8.act_quant_kernel` computes, per block of 128 activations,
    s = max|x| / 448;  y = x / s
so a block that is exactly zero gives s = 0 and y = 0/0 = NaN. With left padding, attention rows at padded
positions are all zero, the o_proj input block is zero, the padded positions become NaN, and the NaN reaches
real tokens through attention (masked weight 0 times NaN value = NaN). Sampling then fails with
"probability tensor contains inf, nan or element < 0" (first Qwen3-14B run, 2026-12-15 01:56).

The fix floors the block maximum at 1e-10 (as vLLM's per-token-group FP8 quantizer does). For any block that
is not exactly zero the result is bit-identical to the original kernel; a zero block now quantizes to zeros.
`pilot.p2.fp8_check` verifies this on real prompts (padded batch vs one prompt at a time).
"""
import torch
import triton
import triton.language as tl
from transformers.integrations import finegrained_fp8 as F8

_ORIG = F8.act_quant


@triton.jit
def _act_quant_kernel_eps(x_ptr, y_ptr, s_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(x)), 1e-10) / 448.0
    y = x / s
    y = y.to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + offs, y)
    tl.store(s_ptr + pid, s)


def act_quant_eps(x: torch.Tensor, block_size: int = 128):
    assert x.is_contiguous()
    assert x.shape[-1] % block_size == 0
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = x.new_empty(*x.size()[:-1], x.size(-1) // block_size, dtype=torch.float32)

    def grid(meta):
        return (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)

    _act_quant_kernel_eps[grid](x, y, s, BLOCK_SIZE=block_size)
    return y, s


def apply():
    F8.act_quant = act_quant_eps


def revert():
    F8.act_quant = _ORIG


def is_fp8(model):
    q = getattr(model.config, "quantization_config", None)
    if q is None:
        return False
    m = q.get("quant_method") if isinstance(q, dict) else getattr(q, "quant_method", None)
    return str(getattr(m, "value", m)) == "fp8"
