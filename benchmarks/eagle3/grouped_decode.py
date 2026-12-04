"""Exercise the released EAGLE-3 Triton decode with one live token and a scrambled KV pool."""

import argparse
import hashlib
import importlib.util
import sys
import types
from pathlib import Path

import torch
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


def check(kernel, prefix, splits):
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
    kernel.decode_attention_fwd(q.detach(), key_pool, value_pool, output, indptr, slots.int(),
                                partials, lse, split_count, splits, dim ** -0.5, 1.0, 1.0)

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="path to the fork's decode_attention.py")
    kernel = load_kernel(parser.parse_args().source)
    check(kernel, 127, 1)
    check(kernel, 511, 4)
