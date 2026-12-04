"""Check the full upstream 4,096-key window; isolate compiler failures in its existing worker."""
from pathlib import Path
import subprocess
import sys

import torch
from triton.experimental import Const, Duplicated

from check import SOURCE_SHA256, TAPE_DIAGNOSTIC, load_kernel


def compare(case):
    source = Path(case.assets['source'])
    scope = 'output + query VJP'
    label = '4 query heads, 4096 keys'
    if case.variant != 'original':
        result = subprocess.run([sys.executable, str(Path(__file__).with_name('check.py')), str(source),
                                 '--ir-dir', str(case.output), '--placement', case.variant],
                                capture_output=True, text=True)
        (case.output / 'compile.log').write_text(result.stdout + result.stderr)
        if result.returncode == 2 and TAPE_DIAGNOSTIC in result.stderr:
            case.record(label, scope, 'Triton AD', None, check='unsupported', detail=TAPE_DIAGNOSTIC)
            return
        result.check_returncode()

    upstream = load_kernel(source, SOURCE_SHA256)
    torch.manual_seed(73)
    n, heads, width = 4096, 4, 128
    q = torch.randn(1, heads, width, dtype=torch.bfloat16, device='cuda')
    k, v = [torch.randn(n, 1, width, dtype=q.dtype, device=q.device) for _ in range(2)]
    seed = torch.randn_like(q)
    positions = torch.arange(n, device='cuda', dtype=torch.int64)
    def ints(*args, dtype=torch.int32):
        return torch.tensor(args, dtype=dtype, device=q.device)
    args = (k, v, ints(0, 1), ints(0, n, dtype=torch.int64), positions, ints(n - 1),
            None, None, None, ints(0), width ** -.5, 1., heads, *q.stride()[:2], *q.stride()[:2],
            *k.stride()[:2], *v.stride()[:2])
    dm, pe, dv, m, bn, warps = upstream._get_block_sizes_for_extend_attention(width, width)
    options = dict(SLIDING_WINDOW_SIZE=n-1, logit_cap=0., xai_temperature_len=-1, Lq=width, Lv=width,
                   BLOCK_DMODEL=dm, BLOCK_DPE=pe, BLOCK_DV=dv, BLOCK_M=m, BLOCK_N=bn,
                   IS_CAUSAL=False, USE_CUSTOM_MASK=False, HAS_SINK=False, num_warps=warps, num_stages=1)
    grid = (1, heads, 1)
    def replay(query, keys, values):
        attn = (query[0] @ keys[:, 0].T * width**-.5).softmax(-1)
        out = (attn @ values[:, 0]).unsqueeze(0)
        grad, = torch.autograd.grad(out, query, seed.to(query.dtype))
        return out, grad
    expected, expected_dq = replay(q.double().requires_grad_(), k.double(), v.double())
    out, dq = torch.empty_like(q), torch.empty_like(q)
    if case.variant == 'original':
        def forward():
            upstream._fwd_kernel_unified[grid](q, out, *args, **options)
        forward()
        torch.testing.assert_close(out.double(), expected, atol=.002, rtol=.02)
        case.record(label, 'upstream forward', 'SGLang', case.time(forward))
        x = q.detach().requires_grad_()
        fn = lambda: replay(x, k, v)
        got, grad = fn()
        implementation = 'PyTorch replay'
    else:
        reverse = case.autodiff(upstream._fwd_kernel_unified)
        shadow = torch.empty_like(seed)
        def fn():
            dq.zero_()
            shadow.copy_(seed)
            reverse[grid](Duplicated(q, dq), Duplicated(out, shadow), *(Const(x) for x in args), **options)
            return out, dq
        got, grad = fn()
        implementation = 'Triton AD'
    for value, truth in ((got, expected), (grad, expected_dq)):
        torch.testing.assert_close(value.double(), truth, atol=.003, rtol=.03)
    case.record(label, scope, implementation, case.time(fn))
