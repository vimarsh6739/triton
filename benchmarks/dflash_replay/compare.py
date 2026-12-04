"""Time the same two-key verifier update through PyTorch replay and the generated query pullback."""
import torch
import torch.nn.functional as F

from dflash_replay import draft_logit, pullback, serve


def compare(case):
    original = case.variant == 'original'
    reverse = None if original else case.autodiff(serve)
    class DraftLogit(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v):
            ctx.save_for_backward(q, k, v)
            return draft_logit(q, k, v)

        @staticmethod
        def backward(ctx, seed):
            return pullback(*ctx.saved_tensors, seed, reverse), None, None

    q = torch.tensor(0., device='cuda', requires_grad=True)
    k = torch.tensor([-1., 1.], device='cuda')
    v = torch.tensor([-2., 2.], device='cuda')
    teacher = torch.tensor(.9, device='cuda')
    logit = (lambda q: ((q * k).softmax(0) * v).sum()) if original else (lambda q: DraftLogit.apply(q, k, v))

    def update():
        pred = logit(q)
        grad, = torch.autograd.grad(F.binary_cross_entropy_with_logits(pred, teacher), q)
        return pred, grad, logit(q.detach() - grad)

    pred, grad, after = update()
    torch.testing.assert_close(pred, torch.zeros_like(q))
    torch.testing.assert_close(grad, torch.full_like(q, -.8))
    torch.testing.assert_close(after, ((.8 * k).softmax(0) * v).sum())
    us = case.time(update)
    case.record('two keys', 'loss, query gradient, updated logit', 'PyTorch replay' if original else 'Triton AD', us)
