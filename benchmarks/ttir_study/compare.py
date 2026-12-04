"""Compare the recurrent projection and softmax derivatives with PyTorch on matched seeds."""
from statistics import median

import torch
from triton.experimental import Const, Duplicated
from placement import recurrent_projection
from softmax import softmax
from scheduled_softmax import softmax_pipeline


def graph_latency(launch, reset):
    """Time graph replay so Python dispatch and seed preparation stay outside the interval."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for _ in range(3):
            if reset:
                reset()
            launch()
        if reset:
            reset()
        with torch.cuda.graph(graph, stream=stream):
            results = launch()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = []
        for _ in range(31):
            if reset:
                reset()
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000)
    return median(samples)


def projection(case, steps):
    torch.manual_seed(23)
    rows, width, decay = 2048, 2048, 0.984375
    w = (torch.randn(rows, width, device="cuda") / width**0.5)
    x = torch.randn_like(w)
    seed = torch.linspace(-0.75, 0.5, rows, device="cuda")
    initial = 0.125
    factor = (1 - decay**steps) / (1 - decay)

    def torch_run():
        # A shared dot product in the original recurrence has one scalar adjoint per row.
        param = w.detach().requires_grad_()
        feature = (param * x).sum(-1)
        state = torch.zeros_like(feature)
        for _ in range(steps):
            state = decay * state + feature
        return state, torch.autograd.grad(state, param, seed)[0] + initial

    if case.pipeline is None:
        method, launch, reset = "PyTorch autograd (shared projection)", torch_run, None
    else:
        kernel = case.autodiff(recurrent_projection)
        dw = torch.empty_like(w)
        out, dout = torch.empty_like(seed), torch.empty_like(seed)

        def reset():
            dw.fill_(initial)
            dout.copy_(seed)

        def launch():
            kernel[(rows,)](Duplicated(w, dw), Const(x), Duplicated(out, dout), Const(decay), Const(steps),
                            WIDTH=width, num_warps=4)
            return out, dw

        reset()
        method = "Triton AD"
    y, grad = launch()
    torch.testing.assert_close(y.double(), (w.double() * x.double()).sum(-1) * factor, atol=6e-5, rtol=4e-5)
    torch.testing.assert_close(grad.double(), initial + x.double() * (seed.double() * factor)[:, None],
                               atol=2e-5, rtol=1e-5)
    case.record(f"recurrent projection T={steps}, W={width}", "forward + VJP(w), CUDA graph", method, graph_latency(launch, reset))


def softmax_case(case, mode, cols, detach=False):
    torch.manual_seed(8)
    x = torch.randn(256, cols, device="cuda", requires_grad=True)
    seed = torch.randn_like(x)
    p = x.double().softmax(-1)
    ref = p * (seed.double() - (p * seed.double()).sum(-1, keepdim=True))
    if case.pipeline is None:
        def launch():
            if mode == "JVP":
                return torch.func.jvp(lambda t: t.softmax(-1), (x,), (seed,))
            y = x.softmax(-1)
            return y, torch.autograd.grad(y, x, seed)[0]
        reset, method = None, "PyTorch AD"
    else:
        differentiate = case.fwddiff if mode == "JVP" else case.autodiff
        ad_mode = "ForwardMode" if mode == "JVP" else "ReverseModeCombined"
        options = {"pass_pipeline": softmax_pipeline(ad_mode, "detach-triton-softmax-shift")} if detach else {}
        kernel = differentiate(softmax, **options)
        y, dx, dy = (torch.empty_like(x) for _ in range(3))

        def reset():
            if mode == "JVP":
                dx.copy_(seed)
            else:
                dx.zero_()
                dy.copy_(seed)

        def launch():
            kernel[(x.shape[0],)](Duplicated(x, dx), Duplicated(y, dy), COLS=cols,
                                  TILE=1 << (cols - 1).bit_length(), num_warps=4)
            return y, dy if mode == "JVP" else dx

        reset()
        method = "Triton AD, detached shift" if detach else "Triton AD"
    y, derivative = launch()
    torch.testing.assert_close(y.double(), p, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(derivative.double(), ref, atol=3e-6, rtol=1e-5)
    case.record(f"softmax cols={cols}", "forward + " + mode, method, case.time(launch, reset))


def compare(case):
    for steps in (4, 32, 128, 512):
        projection(case, steps)
    for cols in (127, 512, 1024, 2048):
        for mode in ("JVP", "VJP"):
            softmax_case(case, mode, cols)
            if case.pipeline is not None:
                softmax_case(case, mode, cols, detach=True)
