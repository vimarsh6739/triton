"""Compare the fused-attention tutorial JVP and causal Q/K/V pullbacks."""
from functools import partial
import importlib
from pathlib import Path

import torch
import triton
from torch.nn.attention import SDPBackend

from attention_vjp import launch, measure, sdpa
from llm_passes import save_schedule, unrolled_ad


def compare(case):
    importlib.import_module('06-fused-attention').benchmark(case)
    triton.set_allocator(lambda size, alignment, stream: torch.empty(size, dtype=torch.int8, device='cuda'))
    cases = [('tile', 31), ('stream-unrolled', 113), ('tutorial-query-blocks', 64), ('tutorial-query-blocks', 128)]
    for name, n in cases:
        torch.manual_seed(23)
        qkv = [torch.randn((1, 2, n, 64), device='cuda', dtype=torch.float16) for _ in range(3)]
        seed = torch.randn_like(qkv[0])
        truth = sdpa([x.double().requires_grad_() for x in qkv], seed.double(), True, SDPBackend.MATH)
        if case.variant == 'original':
            trainable = tuple(x.detach().requires_grad_() for x in qkv)
            fn = lambda: sdpa(trainable, seed, True, SDPBackend.FLASH_ATTENTION)
            impl = 'PyTorch flash SDPA'
        else:
            out, grads = torch.empty_like(seed), [torch.empty_like(x) for x in qkv]
            shadow = torch.empty_like(seed)
            lse = torch.empty(seed.shape[:-1], device='cuda')
            stats = lse, torch.zeros_like(lse)
            template = Path(__file__).with_name('attention_unroll.mlir.in').read_text()
            path = save_schedule(case.output, template.replace('@KEY_TILES@', '2'))
            def fn():
                for g in grads:
                    g.zero_()
                shadow.copy_(seed)
                launch(name, qkv, out, grads, shadow, True, stats=stats,
                       differentiate=partial(unrolled_ad, case.autodiff) if name.startswith('tutorial') else case.autodiff,
                       schedule_for=lambda _: path)
                return out, *grads
            impl = 'Triton AD'
        us, _, _ = measure(fn, truth)
        case.record(f'{name} {n} tokens', 'output + Q/K/V VJP', impl, us)
