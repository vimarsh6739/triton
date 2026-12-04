"""Run the native softmax pass through the experimental Triton AD launcher."""

import torch
from triton.experimental import Duplicated, autodiff
from softmax import softmax


def softmax_pipeline(mode, schedule):
    pipeline = "enzyme-wrap{...},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,cse"
    if schedule:
        # Forward mode embeds the primal TTIR inside the call wrapper.
        pre = f"enzymexla_tt_ext.module(builtin.module({schedule}))" if mode == "ForwardMode" else schedule
        pipeline = f"{pre},{pipeline}"
    return pipeline


def main():
    torch.manual_seed(8)
    x = torch.randn(64, 127, device="cuda")
    u = torch.randn_like(x)
    probabilities = x.double().softmax(-1)
    ref = probabilities * (u.double() - (probabilities * u.double()).sum(-1, keepdim=True))
    for mode in ("ForwardMode", "ReverseModeCombined"):
        for schedule, expected in [(None, 5), ("detach-triton-softmax-shift", 3)]:
            y = torch.full_like(x, float("nan"))
            dx = u.clone() if mode == "ForwardMode" else torch.zeros_like(x)
            dy = torch.full_like(x, float("nan")) if mode == "ForwardMode" else u.clone()
            diff = autodiff(softmax, mode=mode, pass_pipeline=softmax_pipeline(mode, schedule))
            compiled = diff[(64,)](Duplicated(x, dx), Duplicated(y, dy), COLS=127, TILE=128, num_warps=4)
            reductions = compiled.asm["ttir"].count('"tt.reduce"')
            assert reductions == expected, (mode, schedule, reductions)
            torch.testing.assert_close(y, probabilities.float(), atol=2e-6, rtol=1e-5)
            result = dy if mode == "ForwardMode" else dx
            torch.testing.assert_close(result, ref.float(), atol=3e-6, rtol=1e-5)
            print(mode, schedule or "baseline", reductions, (result.double() - ref).abs().max().item())


if __name__ == "__main__":
    main()
