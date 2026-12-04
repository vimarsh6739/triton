"""Check native FlexAttention dispatch with an independent FP64 reference."""

import json
import torch

from torch.nn.attention.flex_attention import flex_attention


def dense(q, k, v):
    return (q @ k.mT * q.shape[-1] ** -0.5).softmax(-1) @ v


def attention(q, k, v):
    return flex_attention(q, k, v, kernel_options={"BACKEND": "TRITON", "USE_TMA": False})


def main():
    torch.manual_seed(17)
    inputs = tuple(
        torch.randn((1, 4, 128, 64), device="cuda", dtype=torch.float16, requires_grad=True) for _ in range(3)
    )
    doubles = tuple(t.detach().double().requires_grad_() for t in inputs)
    dy = torch.randn_like(inputs[0])
    output = torch.compile(attention, fullgraph=True)(*inputs)
    grads = torch.autograd.grad(output, inputs, dy)
    expected = dense(*doubles)
    required = torch.autograd.grad(expected, doubles, dy.double())
    errors = [
        float(((result.detach().double() - ref.detach()).norm() / ref.detach().norm()).item())
        for result, ref in zip((output, *grads), (expected, *required))
    ]
    if max(errors) > 0.005:
        raise AssertionError(errors)
    report = {
        "torch_commit": torch.version.git_version,
        "device": torch.cuda.get_device_name(),
        "forward_and_vjp_relative_l2": dict(zip(("output", "dq", "dk", "dv"), errors)),
    }
    sdpa_inputs = tuple(torch.empty((8, 16, 128, 128), device="cuda", dtype=torch.bfloat16) for _ in range(3))
    report["tritonbench_value_sdpa_backend"] = torch.nn.attention.SDPBackend(
        torch._fused_sdp_choice(*sdpa_inputs)
    ).name
    directions = tuple(torch.randn_like(x) for x in inputs)

    def jvp(fn):
        return lambda *flat: torch.func.jvp(fn, flat[:3], flat[3:])[1]

    for name, fn in (
        ("eager_func_jvp", jvp(attention)),
        ("jvp_of_compiled_flex", jvp(torch.compile(attention, fullgraph=True))),
        ("compiled_func_jvp", torch.compile(jvp(attention), fullgraph=True)),
    ):
        for requires_grad in (False, True):
            key = f"{name}_requires_grad_{requires_grad}"
            primals = tuple(x.detach().requires_grad_(requires_grad) for x in inputs)
            try:
                actual = fn(*primals, *directions)
            except Exception as exc:
                report[key] = {"exception": type(exc).__name__, "message": str(exc).splitlines()[0][:250]}
            else:
                _, ref = torch.func.jvp(dense, doubles, tuple(t.double() for t in directions))
                report[key] = {
                    "relative_l2": float(((actual.double() - ref).norm() / ref.norm()).detach().item())
                }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
