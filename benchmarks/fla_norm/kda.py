"""Exercise the generated paired normalization in the original chunk KDA operator."""
import argparse
import csv
from pathlib import Path

import torch
import triton
from fla.ops.kda import chunk_kda

from kernels import normalize_pair, saved_pullback


class NormalizeQK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, opt, pipeline=None):
        if q.shape != k.shape or q.dtype != torch.bfloat16 or not (q.is_contiguous() and k.is_contiguous()):
            raise ValueError("This fixture expects matching contiguous BF16 Q/K")
        ctx.bt, ctx.warps = 16, 4
        ys, rs = normalize_pair(q, k, 1e-6, ctx.bt, ctx.warps)
        ctx.save_for_backward(*ys, *rs)
        ctx.opt = opt
        ctx.pipeline = pipeline
        return ys

    @staticmethod
    def backward(ctx, dq, dk):
        q, k, qr, kr = ctx.saved_tensors
        rows, width = q.numel() // q.shape[-1], q.shape[-1]
        gq, gk = torch.empty_like(q), torch.empty_like(k)
        kernel = saved_pullback(rows, width, 'bf16', ctx.bt, ctx.warps, ctx.opt, True, fold=True, pipeline=ctx.pipeline)
        kernel[(triton.cdiv(rows, ctx.bt), 2, 1)](q, k, qr, kr, dq.contiguous(), dk.contiguous(), gq, gk)
        return (gq, gk, None, None)[:len(ctx.needs_input_grad)]


def main(argv=None, case=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--opt', default='enzymexlamlir-opt')
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args(argv)
    results = []
    for seq, heads, dim in [(127, 2, 64), (257, 16, 128)]:
        torch.manual_seed(73)
        shape = (1, seq, heads, dim)
        q, k, v = [torch.randn(shape, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
        gate = torch.nn.functional.logsigmoid(torch.randn(shape, device='cuda'))
        beta = torch.rand(shape[:-1], device='cuda', dtype=torch.bfloat16)
        seed = torch.randn_like(v)
        inputs = [x.requires_grad_() for x in (q, k, v, gate, beta)]
        def run(paired):
            pipeline = case.pipeline if case is not None else None
            qk = NormalizeQK.apply(q, k, args.opt, pipeline) if paired else (q, k)
            out, _ = chunk_kda(*qk, v, gate, beta, use_qk_l2norm_in_kernel=not paired)
            return out, *torch.autograd.grad(out, inputs, seed)

        reference = [x.detach() for x in run(False)]
        methods = (case.variant != 'original',) if case is not None else (True,)
        for paired in methods:
            values = run(paired)
            for name, value, expected in zip(('output', 'dq', 'dk', 'dv', 'dgate', 'dbeta'), values, reference):
                err = ((value.double() - expected.double()).norm() / expected.double().norm()).item()
                assert err < .01, (seq, name, err)
                results.append((seq, heads, dim, name, err))
            print(seq, heads, dim, results[-6:], flush=True)
            if case is not None:
                us = case.time(lambda: run(paired), rounds=11)
                case.record(f'chunk KDA {seq} tokens', 'output + five input gradients',
                            'Triton AD' if paired else 'FLA', us)
    with args.output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(('tokens', 'heads', 'head_dim', 'output', 'rel_l2_vs_fla'))
        w.writerows(results)


if __name__ == '__main__':
    main()
