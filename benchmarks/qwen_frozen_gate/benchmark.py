"""Compare FLA's Qwen output gate and the TTIR backward for frozen norm weights."""

import argparse
import csv
import random
import statistics
from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl
from fla.modules.norm.fused_norm_gate import layer_norm_gated_fwd, layer_norm_gated_bwd, layer_norm_gated_bwd_kernel
from fla.utils import get_multiprocessor_count


@cache
def frozen_fla_kernel():
    """Preserve FLA's original input-gradient arithmetic and suppress only its three dw operations."""
    original = layer_norm_gated_bwd_kernel.fn.fn
    kernel = triton.jit(original.fn, do_not_specialize=['T'])
    source = original.src
    for statement in ('b_dw = tl.zeros((BT, BD), dtype=tl.float32)',
                      'b_dw += tl.where(m_t[:, None], b_dy * b_xhat, 0.0)',
                      'tl.store(dw + i_s * D + o_d, tl.sum(b_dw, axis=0), mask=m_d)'):
        if source.count(statement) != 1:
            raise ValueError('Expected the pinned FLA dw calculation')
        line, = [line for line in source.splitlines() if line.strip() == statement]
        indent = line[:len(line)-len(line.lstrip())]
        source = source.replace(line, indent+'if dw is not None:\n    '+line)
    kernel._unsafe_update_src(source)
    return kernel


def same_schedule_without_dw(x, g, w, dy, r, dx, dg):
    rows, width = x.shape
    groups = min(get_multiprocessor_count(x.device.index), rows)
    block = triton.cdiv(rows, groups)
    # Run stock first. The benchmark compares its actual autotuned tile and warp count.
    config = layer_norm_gated_bwd_kernel.fn.best_config
    frozen_fla_kernel()[(groups,)](
        x, g, w, None, None, dy, dx, dg, None, None, None, None, None, r, rows, block,
        D=width, BD=triton.next_power_of_2(width), NB=triton.cdiv(rows, 65536),
        ACTIVATION='silu', IS_RMS_NORM=True, STORE_DRESIDUAL=False, HAS_DRESIDUAL=False,
        HAS_WEIGHT=True, HAS_BIAS=False, RECOMPUTE_OUTPUT=False, **config.all_kwargs())


@triton.jit
def hand_frozen(x, g, w, dy, rstd, dx, dg, T, D: tl.constexpr, BT: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * BT + tl.arange(0, BT)
    cols = tl.arange(0, D)
    offsets = rows[:, None] * D + cols[None, :]
    mask = rows[:, None] < T
    a = tl.load(x + offsets, mask, other=0.).to(tl.float32)
    gate = tl.load(g + offsets, mask, other=0.).to(tl.float32)
    seed = tl.load(dy + offsets, mask, other=0.).to(tl.float32)
    weight = tl.load(w + cols).to(tl.float32)
    inv = tl.load(rstd + rows, rows < T, other=0.)
    xhat = a * inv[:, None]
    sig = tl.sigmoid(gate)
    da = seed * (gate * sig) * weight[None, :]
    proj = tl.sum(da * xhat, 1) / D
    tl.store(dx + offsets, (da - xhat * proj[:, None]) * inv[:, None], mask)
    tl.store(dg + offsets, seed * (xhat * weight[None, :]) * (sig + gate * sig * (1 - sig)), mask)


def functions(x, g, w, dy, compiled, full):
    rows, width = x.shape
    grid = (triton.cdiv(rows, 16), 1, 1)

    def forward():
        y, _, r, _ = layer_norm_gated_fwd(x, g, w, None, activation='silu', eps=1.e-6, is_rms_norm=True)
        return y, r

    original_y, original_r = forward()

    def run(implementation):
        y, r = forward() if full else (original_y, original_r)
        if implementation == 'stock':
            dx, dg, _, _, _ = layer_norm_gated_bwd(dy, x, g, w, None, activation='silu', eps=1.e-6,
                                                   rstd=r, is_rms_norm=True)
        else:
            dx, dg = torch.empty_like(x), torch.empty_like(g)
            if implementation == 'hand':
                hand_frozen[grid](x, g, w, dy, r, dx, dg, rows, D=width, BT=16, num_warps=4)
            elif implementation == 'stock-frozen':
                same_schedule_without_dw(x, g, w, dy, r, dx, dg)
            else:
                compiled[grid](x, dx, g, dg, y, dy, w, r, 1.e-6, rows)
        return y, dx, dg
    return {key: (lambda k=key: run(k)) for key in ('stock', 'stock-frozen', 'hand', 'ad')}


def bench(fns, count, per_graph):
    graphs, values = {}, {}
    for name, fn in fns.items():
        fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(per_graph):
                values[name] = fn()
        graphs[name] = g
    rng = random.Random(6143)
    samples = {k: [] for k in fns}
    for j in range(count + 4):
        order = list(fns)
        rng.shuffle(order)
        for name in order:
            e0, e1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            e0.record()
            graphs[name].replay()
            e1.record()
            e1.synchronize()
            if j >= 4:
                samples[name].append(e0.elapsed_time(e1) * 1000 / per_graph)
    return samples, values


def reference(x, g, w, dy):
    a, b = (v.double().requires_grad_() for v in (x, g))
    y = a * torch.rsqrt(a.square().mean(-1, keepdim=True) + 1.e-6) * w.double() * b * b.sigmoid()
    return (y, *torch.autograd.grad(y, (a, b), dy.double()))


def errors(values, ref):
    errors = tuple(((a.double() - b).norm() / b.norm()).item() for a, b in zip(values, ref))
    assert max(errors) < .012
    return errors


def main(argv=None, method=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ttir', type=Path, required=True)
    p.add_argument('--rows', type=int, nargs='+', default=[127, 6304, 32768, 65536])
    p.add_argument('--repeat', type=int, default=31)
    p.add_argument('--replays', type=int, default=8)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=1023)
    args = p.parse_args(argv)
    torch.manual_seed(args.seed)
    compiled = None if method == 'stock' else triton.compile(str(args.ttir), options=dict(num_warps=4))
    with args.output.open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('rows', 'mode', 'method', 'error_y', 'error_dx', 'error_dg', 'rep', 'us'))
        for rows in args.rows:
            x, g, dy = [torch.randn((rows, 128), device='cuda', dtype=torch.bfloat16) for _ in range(3)]
            w = torch.randn(128, device='cuda', dtype=torch.bfloat16)
            x[0].zero_()
            x[-1].mul_(1.e-5)
            ref = reference(x, g, w, dy)
            for mode in ('backward', 'forward+backward'):
                fns = functions(x, g, w, dy, compiled, mode == 'forward+backward')
                if method is not None:
                    fns = {method: fns[method]}
                before = dy.clone()
                for fn in fns.values():
                    errors(fn(), ref)
                times, values = bench(fns, args.repeat, args.replays)
                for k, samples in times.items():
                    err = errors(values[k], ref)
                    print(rows, mode, k, statistics.median(samples), err, flush=True)
                    writer.writerows((rows, mode, k, *err, i, t) for i, t in enumerate(samples))
                assert torch.equal(before, dy)
                f.flush()


if __name__ == '__main__':
    main()
