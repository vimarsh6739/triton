"""Ask Liger's released rotary autograd function for differentiable frequency tables."""

import torch
from liger_kernel.ops.rope import LigerRopeFunction


if __name__ == "__main__":
    q, k = [torch.randn(1, 6, 196, 64, device="cuda", requires_grad=True) for _ in range(2)]
    cosine, sine = [torch.randn(196, 64, device="cuda", requires_grad=True) for _ in range(2)]
    out = LigerRopeFunction.apply(q, k, cosine, sine)
    seed = tuple(torch.randn_like(z) for z in out)
    gradients = torch.autograd.grad(out, (q, k, cosine, sine), seed, allow_unused=True)
    for name, gradient in zip(("query", "key", "cos", "sin"), gradients, strict=True):
        print(name, gradient.shape if gradient is not None else None)
