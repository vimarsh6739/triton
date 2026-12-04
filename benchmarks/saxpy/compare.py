"""Time the primal and its y gradient together on the SAXPY teaching inputs."""
import torch
import triton
from triton.experimental import Const, Duplicated
from saxpy import saxpy, saxpy_time


def compare(case):
    n, block, a = 257, 64, 2.
    x = torch.arange(n, device="cuda", dtype=torch.float32)
    y = torch.ones_like(x, requires_grad=True)
    seed = torch.linspace(-1, 1, n, device=x.device)
    for steps in (None, 0, 1, 3, 16):
        def reference():
            out = a * x + y
            for _ in range(steps or 0):
                out = a * out + y
            return out, torch.autograd.grad(out, y, seed)[0]

        expected = reference()
        if case.pipeline is None:
            launch = reference
            prepare = None
            method = "PyTorch autograd"
        else:
            kernel = case.autodiff(saxpy if steps is None else saxpy_time)
            s, ds, dy = (torch.empty_like(x) for _ in range(3))
            args = () if steps is None else (Const(steps),)

            def prepare():
                ds.copy_(seed)
                dy.zero_()

            def launch():
                kernel[(triton.cdiv(n, block),)](Duplicated(s, ds), Const(x), Duplicated(y, dy),
                                                  Const(a), Const(n), *args, BLOCK=block)
                return s, dy

            prepare()
            method = "Triton AD"
        actual = launch()
        for v, ref in zip(actual, expected):
            torch.testing.assert_close(v, ref)
        if case.pipeline is not None:
            assert not torch.count_nonzero(ds).item()
        name = "straight" if steps is None else f"loop T={steps}"
        case.record(name, "forward + VJP(y), N=257", method, case.time(launch, prepare))
