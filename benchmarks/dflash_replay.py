"""One draft query, two tokens, one gradient update from a verifier's prediction."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.experimental import Const, Duplicated, autodiff


@triton.jit
def serve(q, k, v, out):
    i = tl.arange(0, 2)
    weights = tl.softmax(tl.load(q) * tl.load(k + i))
    tl.store(out, tl.sum(weights * tl.load(v + i), 0))


def replay(q, k, v):
    weights = torch.softmax(q * k, dim=0)
    return (weights * v).sum()


if __name__ == "__main__":
    # A scalar stands in for the request's query adapter. K and V are fixed.
    q = torch.tensor(0.0, device="cuda", requires_grad=True)
    k = torch.tensor([-1.0, 1.0], device="cuda")
    v = torch.tensor([-2.0, 2.0], device="cuda")
    teacher = torch.tensor(0.9, device="cuda")  # verifier's P(token 1)

    # Two-token vocabulary with logits [0, attention output].
    logit = torch.empty_like(q)
    serve[(1,)](q, k, v, logit, num_warps=1)
    before = logit.sigmoid().item()

    # The replay computes the same logit so PyTorch can differentiate the loss.
    replay_logit = replay(q, k, v)
    torch.testing.assert_close(replay_logit, logit)
    F.binary_cross_entropy_with_logits(replay_logit, teacher).backward()

    # TTIR AD can take the same gradient directly through the serving kernel.
    dlogit = logit.sigmoid() - teacher  # derivative of binary cross entropy
    dq = torch.zeros_like(q)
    autodiff(serve)[(1,)](
        Duplicated(q, dq), Const(k), Const(v), Duplicated(logit, dlogit), num_warps=1,
    )
    torch.testing.assert_close(dq, q.grad)

    q_next = q.detach() - dq  # one SGD step, learning rate 1
    serve[(1,)](q_next, k, v, logit, num_warps=1)
    torch.testing.assert_close(logit, replay(q_next, k, v))
    print(f"dL/dq: replay {q.grad.item():.3f}, Triton AD {dq.item():.3f}")
    print(f"P(token 1): {before:.3f} -> {logit.sigmoid().item():.3f} (verifier {teacher.item():.3f})")
