"""Run the iMF inference port's dtype view and a differentiable view on a known rotation."""

import torch


def quarter_turn(x, phase):
    return (x.view(torch.complex64) * phase).view(x.dtype)


def differentiable_turn(x, phase):
    pairs = torch.view_as_complex(x.reshape(-1, 2))
    return torch.view_as_real(pairs * phase).reshape(x.shape)


if __name__ == "__main__":
    x = torch.tensor([1., 2., 3., 4.])
    dx = torch.tensor([5., 6., 7., 8.])
    phase = torch.tensor(1j)
    for fn in (quarter_turn, differentiable_turn):
        y, dy = torch.func.jvp(lambda p: fn(p, phase), (x,), (dx,))
        print(fn.__name__, y.tolist(), dy.tolist())
    expected = torch.tensor([-6., 5., -8., 7.])
    torch.testing.assert_close(dy, expected)
