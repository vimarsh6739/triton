"""Differentiate the released four-way SGLang decode merge and check both inputs."""

import argparse
from pathlib import Path

import torch
from triton.experimental import Const, Duplicated, TTIRTransform, autodiff

from grouped_decode import load_kernel


def check(reverse, tokens, splits, active):
    heads, max_splits, dim = 32, 4, 128
    torch.manual_seed(111)
    values = torch.randn(1, heads, max_splits, dim, device="cuda")
    lse = torch.randn(1, heads, max_splits, device="cuda")
    seed = torch.randn(1, heads, dim, device="cuda")
    output = torch.empty_like(seed)
    dvalues, dlse = torch.zeros_like(values), torch.zeros_like(lse)
    output_seed = seed.clone()
    indptr = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    counts = torch.tensor([splits], device="cuda", dtype=torch.int32)
    compiled = reverse[(1, heads)](
        Duplicated(values, dvalues), Duplicated(lse, dlse), Duplicated(output, output_seed),
        1.0, Const(indptr), Const(counts), None,
        values.stride(0), values.stride(1), values.stride(2), output.stride(0), output.stride(1),
        MAX_KV_SPLITS=max_splits, MIN_BLOCK_KV=32, BLOCK_DV=dim, Lv=dim, HAS_SINK=False,
        USE_PDL=False, num_warps=4, num_stages=2,
    )

    # Stage 1 provides a normalized value vector and a log-sum-exp per live split.
    # Excluding empty splits from this reference also checks that both gradients
    # are zero in the unused storage. A split covers at least 32 tokens.
    v = values.double().requires_grad_()
    log_z = lse.double().requires_grad_()
    ref = (v[:, :, :active] * log_z[:, :, :active].softmax(-1).unsqueeze(-1)).sum(2)
    dv, dlog_z = torch.autograd.grad((ref * seed).sum(), (v, log_z))
    print(f"{tokens} tokens, {active} live splits")
    for name, got, want in (("output", output, ref), ("dMid_O", dvalues, dv), ("dMid_Lse", dlse, dlog_z)):
        err = (got.double() - want).abs().max().item()
        print(f"  {name} max absolute error {err:.3g}")
        torch.testing.assert_close(got.double(), want, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(output_seed, torch.zeros_like(seed))
    return compiled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the fork's decode_attention.py")
    parser.add_argument("--unroll", choices=("before", "after", "none"), default="before")
    parser.add_argument("--ir", type=Path, help="save the derivative TTIR")
    args = parser.parse_args()
    module = load_kernel(args.source)
    schedule = TTIRTransform(Path(__file__).with_name("unroll_splits.mlir").read_text())
    reverse = autodiff(
        module._fwd_kernel_stage2, mode="ReverseModeCombined", keep_temps=True,
        pre_ad=schedule if args.unroll == "before" else None,
        post_ad=schedule if args.unroll == "after" else None,
    )
    compiled = check(reverse, tokens=512, splits=4, active=4)
    check(reverse, tokens=37, splits=4, active=2)
    check(reverse, tokens=127, splits=2, active=2)
    if args.ir:
        args.ir.write_text(compiled.asm["ttir"])


if __name__ == "__main__":
    main()
