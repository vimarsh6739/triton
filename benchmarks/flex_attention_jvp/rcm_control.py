"""Load the released dense rCM JVP kernel without the model's reverse-mode dependencies."""

import ast
import hashlib
from pathlib import Path

import torch
import triton
from torch._inductor.codecache import PyCodeCache

SOURCE_SHA = "9aac2d3fee9b63f0bbaf5446a06b16775429f51000a0087c243975ca19f550c0"


def specialize_query(text):
    # The two zero tangent products vanish when the text prompt is fixed.
    text = text.replace(" + tl.dot(q, tk).to(tl.float32)", "")
    return text.replace("A_i = tl.dot(p, tv, A_i)", "")


def dense_kernel_source(root: Path):
    file = root / "rcm/utils/flash_attention_jvp_triton.py"
    source = file.read_text()
    if hashlib.sha256(file.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("Use the rCM revision pinned in README.md")
    nodes = ast.parse(source).body
    configs = next(n for n in nodes if isinstance(n, ast.Assign) and n.targets[0].id == "configs")
    fn = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == "_attn_fwd")
    lines = source.splitlines()
    return "\n".join(lines[configs.lineno - 1 : fn.end_lineno])


def load_kernel(root: Path, query_only=False, value_only=False, score_mod=None):
    text = "import triton\nimport triton.language as tl\n" + dense_kernel_source(root) + "\n"
    if query_only:
        text = specialize_query(text)
    if value_only:
        # K and Q are fixed. Keep the running P dV product and its normalization.
        text = text.replace("tO_i = A_i + B_i - mu_i[:, None] * O_i", "tO_i = A_i")
    if score_mod == "relative":
        # rCM accumulates in base 2. A positional bias has zero input tangent.
        text = text.replace(
            "qk = tl.where",
            "qk += (offs_m[:, None] - n_idx[None, :]) * 1.4426950408889634\n        qk = tl.where",
        )
    return PyCodeCache.load(text)._attn_fwd


def make_control(kernel, qkv, tangents):
    q, k, v = qkv
    b, h, queries, d = q.shape
    keys = k.shape[2]
    out = q.new_empty(q.shape)
    tangent = torch.empty_like(out)
    lse = torch.empty((b, h, queries), device=q.device, dtype=torch.float32)
    directions = [torch.zeros_like(x) if dx is None else dx for x, dx in zip(qkv, tangents)]
    grid = lambda meta: (triton.cdiv(queries, meta["BLOCK_M"]), b * h, 1)

    def launch():
        return kernel[grid](
            q,
            k,
            v,
            *directions,
            d**-0.5,
            lse,
            out,
            tangent,
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *out.stride(),
            b,
            h,
            queries,
            keys,
            d,
            d
        )

    return launch, (out, tangent)
