"""Use the two-key Triton attention kernel directly in a PyTorch training step."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.library import custom_op, triton_op, wrap_triton
from triton.experimental import Const, Duplicated, autodiff

@triton.jit
def serve(q, k, v, out):
    i = tl.arange(0, 2)
    weights = tl.softmax(tl.load(q) * tl.load(k + i))
    tl.store(out, tl.sum(weights * tl.load(v + i), 0))


@triton_op("dflash_mwe::draft_logit", mutates_args=())
def draft_logit(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    if q.shape != () or k.shape != (2,) or v.shape != (2,):
        raise ValueError("expected a scalar query, two keys and two values")
    out = torch.empty_like(q)
    wrap_triton(serve)[(1,)](q, k.contiguous(), v.contiguous(), out, num_warps=1)
    return out


# The Enzyme launcher compiles TTIR at runtime. Expose it as one PyTorch operator.
@custom_op("dflash_mwe::query_vjp", mutates_args=(), device_types="cuda")
def query_vjp(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    return pullback(q, k, v, seed, autodiff(serve))


def pullback(q, k, v, seed, reverse):
    dq = torch.zeros_like(q)
    # Combined reverse writes its primal result and consumes its output seed.
    output = torch.empty_like(q)
    reverse[(1,)](
        Duplicated(q, dq), Const(k.contiguous()), Const(v.contiguous()),
        Duplicated(output, seed.clone()), num_warps=1,
    )
    return dq


@query_vjp.register_fake
def _(q, k, v, seed):
    return torch.empty_like(q)


def setup_context(ctx, inputs, output):
    q, k, v = inputs
    if k.requires_grad or v.requires_grad:
        raise ValueError("this example differentiates only the query; pass fixed K and V")
    ctx.save_for_backward(q, k, v)


def backward(ctx, grad_logit):
    q, k, v = ctx.saved_tensors
    return query_vjp(q, k, v, grad_logit), None, None


draft_logit.register_autograd(backward, setup_context=setup_context)


if __name__ == "__main__":
    q = torch.tensor(0.0, device="cuda", requires_grad=True)
    k = torch.tensor([-1.0, 1.0], device="cuda")
    v = torch.tensor([-2.0, 2.0], device="cuda")
    teacher = torch.tensor(0.9, device="cuda")

    logit = draft_logit(q, k, v)
    F.binary_cross_entropy_with_logits(logit, teacher).backward()
    replay = (torch.softmax(q * k, dim=0) * v).sum()
    reference, = torch.autograd.grad(F.binary_cross_entropy_with_logits(replay, teacher), q)
    torch.testing.assert_close(logit, replay)
    torch.testing.assert_close(q.grad, reference)
    torch.testing.assert_close(q.grad, torch.full_like(q, -0.8))

    q_next = q.detach() - q.grad
    after = draft_logit(q_next, k, v)
    torch.testing.assert_close(after, (torch.softmax(q_next * k, dim=0) * v).sum())
    print(f"dL/dq {q.grad.item():.3f}, P(token 1) {logit.sigmoid().item():.3f} -> {after.sigmoid().item():.3f}")
