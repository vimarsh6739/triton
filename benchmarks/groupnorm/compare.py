"""Time original Liger GroupNorm and each generated pullback on matched full calls."""
import torch
from liger_kernel.transformers.group_norm import LigerGroupNorm
from triton_ad import ADGroupNorm


def compare(case):
    torch.manual_seed(51)
    for shape, groups, dtype in [((3, 30, 47), 10, torch.float32),
                                 ((8, 4096, 512), 1024, torch.bfloat16)]:
        x = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
        seed = torch.randn_like(x)
        if case.pipeline is None:
            layers = [("upstream Liger", LigerGroupNorm(shape[1], groups))]
        else:
            layers = [(name, ADGroupNorm(shape[1], groups, value_vjp=value, pipeline=case.pipeline))
                      for name, value in [("pointer VJP", False), ("tile-value VJP", True)]]
        for name, layer in layers:
            layer = layer.to(device=x.device, dtype=dtype)
            xs = (x, layer.weight, layer.bias)
            refs = [a.detach().double().requires_grad_() for a in xs]
            expected = torch.nn.functional.group_norm(refs[0], groups, *refs[1:], layer.variance_epsilon)
            expected_grad = torch.autograd.grad(expected, refs, seed.double())

            def launch():
                y = layer(x)
                return y, *torch.autograd.grad(y, xs, seed)

            for actual, reference in zip(launch(), (expected, *expected_grad)):
                rel = float((actual.double() - reference).norm() / reference.norm().clamp_min(1e-15))
                assert rel < (0.03 if dtype == torch.bfloat16 else 1e-4), (name, shape, rel)
            case.record(f"{shape}, {dtype}", "forward + VJP(x,weight,bias)", name, case.time(launch))
