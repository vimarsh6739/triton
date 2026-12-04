"""Exercise the released EAGLE-3 Triton decode with one live token and a scrambled KV pool."""

import argparse
import hashlib
import importlib.util
import sys
import types
from pathlib import Path

import torch
from triton.experimental import Const, Duplicated, autodiff
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def load_kernel(path):
    """Load the upstream file directly. Its one SGLang import is the platform query."""
    path = Path(path)
    print("decode_attention.py SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    spec = importlib.util.spec_from_file_location("sglang_eagle3_decode_attention", path)
    module = importlib.util.module_from_spec(spec)
    if importlib.util.find_spec("sglang") is None:
        platform = types.ModuleType("sglang.srt.utils")
        platform.is_hip = lambda: torch.version.hip is not None
        sys.modules[platform.__name__] = platform
    # Triton resolves the module by name while compiling its kernels.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_decode(kernel, prefix, splits, case=None):
    heads, kv_heads, dim = 32, 8, 128
    capacity = prefix * 2 + 33
    torch.manual_seed(901 + prefix)
    options = dict(device="cuda", dtype=torch.bfloat16)
    history_k = torch.randn(prefix, kv_heads, dim, **options)
    history_v = torch.randn_like(history_k)
    live_k = torch.randn(1, kv_heads, dim, requires_grad=True, **options)
    live_v = torch.randn_like(live_k, requires_grad=True)
    q = torch.randn(1, heads, dim, requires_grad=True, **options)

    slots = torch.randperm(capacity, device="cuda")[:prefix + 1]
    key_pool = torch.full((capacity, kv_heads, dim), float("nan"), **options)
    value_pool = torch.full_like(key_pool, float("nan"))
    with torch.no_grad():
        key_pool[slots] = torch.cat([history_k, live_k])
        value_pool[slots] = torch.cat([history_v, live_v])

    output = torch.empty_like(q)
    partials = torch.empty((1, heads, splits, dim), device="cuda", dtype=torch.float32)
    lse = torch.empty_like(partials[..., 0], memory_format=torch.contiguous_format)
    indptr = torch.tensor([0, prefix + 1], device="cuda", dtype=torch.int32)
    split_count = torch.tensor([splits], device="cuda", dtype=torch.int32)
    indices = slots.int()

    def forward():
        kernel.decode_attention_fwd(q.detach(), key_pool, value_pool, output, indptr, indices,
                                    partials, lse, split_count, splits, dim ** -0.5, 1.0, 1.0)

    forward()

    # With one current token every preceding slot is visible. Only current Q/K/V
    # receive gradients in the TTS fallback. The history is constant.
    keys = torch.cat([history_k, live_k]).double().transpose(0, 1)
    values = torch.cat([history_v, live_v]).double().transpose(0, 1)
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(q.double().transpose(0, 1)[None],
                                                   keys[None], values[None], enable_gqa=True)
    reference = reference.squeeze(0).transpose(0, 1)
    torch.testing.assert_close(output.double(), reference, atol=0.006, rtol=0.012)
    difference = output.double() - reference
    rel_error = difference.norm() / reference.norm()
    gradients = torch.autograd.grad((reference * torch.randn_like(q)).sum(), (q, live_k, live_v))
    grad_norms = tuple(g.float().norm().item() for g in gradients)
    assert min(grad_norms) > 0
    print(f"Prefix {prefix}, {splits} split(s), forward relative L2 {rel_error.item():.5g}")
    print(f"Reference gradient norms: Q={grad_norms[0]:.4g}, K={grad_norms[1]:.4g}, V={grad_norms[2]:.4g}")

    if case is not None:
        case.record(f'{prefix} history tokens', 'upstream grouped decode forward', 'SGLang', case.time(forward))


def check_merge(reverse, tokens, splits, active, case=None):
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

    def generated():
        return reverse[(1, heads)](
            Duplicated(values, dvalues), Duplicated(lse, dlse), Duplicated(output, output_seed),
            1.0, Const(indptr), Const(counts), None,
            values.stride(0), values.stride(1), values.stride(2), output.stride(0), output.stride(1),
            MAX_KV_SPLITS=max_splits, MIN_BLOCK_KV=32, BLOCK_DV=dim, Lv=dim, HAS_SINK=False,
            USE_PDL=False, num_warps=4, num_stages=2,
        )

    def reset():
        dvalues.zero_()
        dlse.zero_()
        output_seed.copy_(seed)

    def replay(v, log_z):
        ref = (v[:, :, :active] * log_z[:, :, :active].softmax(-1).unsqueeze(-1)).sum(2)
        return ref, *torch.autograd.grad(ref, (v, log_z), seed.to(ref.dtype))

    # Stage 1 provides a normalized value vector and a log-sum-exp per live split.
    # Excluding empty splits from this reference also checks that both gradients
    # are zero in the unused storage. A split covers at least 32 tokens.
    v = values.double().requires_grad_()
    log_z = lse.double().requires_grad_()
    ref, dv, dlog_z = replay(v, log_z)
    label = f'{tokens} tokens, {active} live splits'
    if case is not None and case.variant == 'original':
        x, z = values.requires_grad_(), lse.requires_grad_()
        for got, want in zip(replay(x, z), (ref, dv, dlog_z)):
            torch.testing.assert_close(got.double(), want.double(), atol=2e-5, rtol=2e-5)
        case.record(label, 'merge output + partial VJP', 'PyTorch replay', case.time(lambda: replay(x, z)))
        return
    compiled = generated()
    print(f"{tokens} tokens, {active} live splits")
    for name, got, want in (("output", output, ref), ("dMid_O", dvalues, dv), ("dMid_Lse", dlse, dlog_z)):
        err = (got.double() - want).abs().max().item()
        print(f"  {name} max absolute error {err:.3g}")
        torch.testing.assert_close(got.double(), want, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(output_seed, torch.zeros_like(seed))
    if case is not None:
        case.record(label, 'merge output + partial VJP', 'Triton AD', case.time(generated, prepare=reset))
    return compiled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the fork's decode_attention.py")
    parser.add_argument("--unroll", choices=("before", "after", "none"), default="before")
    parser.add_argument("--ir", type=Path, help="save the derivative TTIR")
    args = parser.parse_args()
    module = load_kernel(args.source)
    check_decode(module, 127, 1)
    check_decode(module, 511, 4)
    from triton.experimental import TTIRTransform
    schedule = TTIRTransform(Path(__file__).with_name("unroll_splits.mlir").read_text())
    reverse = autodiff(
        module._fwd_kernel_stage2, mode="ReverseModeCombined",
        pre_ad=schedule if args.unroll == "before" else None,
        post_ad=schedule if args.unroll == "after" else None,
    )
    compiled = check_merge(reverse, tokens=512, splits=4, active=4)
    check_merge(reverse, tokens=37, splits=4, active=2)
    check_merge(reverse, tokens=127, splits=2, active=2)
    if args.ir:
        args.ir.write_text(compiled.asm["ttir"])


if __name__ == "__main__":
    main()
