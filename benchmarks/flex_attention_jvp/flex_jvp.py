"""Differentiate the Triton forward kernel emitted by PyTorch's FlexAttention backend."""

from unittest.mock import patch
from dataclasses import dataclass

import torch
from torch._inductor.codecache import PyCodeCache
from torch._inductor.utils import run_and_get_code
from torch.nn.attention.flex_attention import flex_attention
from triton.experimental import Const, Duplicated, fwddiff


@dataclass
class CapturedForward:
    fn: object
    grid: tuple
    config: object
    auxiliary: list
    output: torch.Tensor


def emitted_kernel(q, k, v, score_mod=None, tile=None):
    options = {"BACKEND": "TRITON", "USE_TMA": False}
    if tile is not None:
        options.update(BLOCK_M=tile[0], BLOCK_N=tile[1])

    def attention(q, k, v):
        return flex_attention(q, k, v, score_mod=score_mod, kernel_options=options)

    _, (source,) = run_and_get_code(torch.compile(attention, fullgraph=True, dynamic=False), q, k, v)
    module = PyCodeCache.load(source)
    operators = [
        op for name, op in vars(module).items() if name.startswith("triton_tem_") and "flex_attention" in name
    ]
    if len(operators) != 1:
        raise ValueError(f"Expected one emitted FlexAttention kernel, got {len(operators)}")
    op = operators[0]
    with patch.object(op, "run", wraps=op.run) as capture:
        module.call([q, k, v])
    args = capture.call_args.args
    names = op.fn.arg_names
    if names != [
        "arg_Q",
        "arg_K",
        "arg_V",
        "arg_LSE",
        "arg_MAX",
        "arg_KV_NUM_BLKS",
        "arg_KV_IDX",
        "arg_FULL_KV_NUM_BLKS",
        "arg_FULL_KV_IDX",
        "out_ptr0",
    ]:
        raise ValueError(f"Unexpected Inductor ABI {names}")
    if len(args) != len(names) + 3 or any(a.data_ptr() != t.data_ptr() for a, t in zip(args, (q, k, v))):
        raise ValueError("Unsupported wrapper arguments or input order")
    config = op.launchers[0].config
    # Optional full-block pointers are unused for a dense mask. Give Triton's direct
    # JIT binder a typed, non-null pointer when Inductor supplied an empty sentinel.
    extra = [a if a.numel() else a.new_empty((1,)) for a in args[3:9]]
    return CapturedForward(op.fn, tuple(args[-3:]), config, extra, args[9])


def make_jvp(kernel, primals, tangents, *, differentiate=fwddiff):
    y, dy = torch.empty_like(kernel.output), torch.empty_like(kernel.output)
    active = [Duplicated(x, dx) if dx is not None else Const(x) for x, dx in zip(primals, tangents)]
    # This shape is for the synthetic Enzyme wrapper. Inductor sets the real tile
    # extents and strides in the emitted Triton kernel.
    derivative = differentiate(kernel.fn, tensor_shape=1)

    def launch():
        return derivative[kernel.grid](
            *active,
            *(Const(a) for a in kernel.auxiliary),
            Duplicated(y, dy),
            num_warps=kernel.config.num_warps,
            num_stages=kernel.config.num_stages,
        )

    compiled = launch()
    return launch, (y, dy), compiled
