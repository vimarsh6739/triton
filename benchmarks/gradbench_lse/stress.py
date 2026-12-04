"""Check the generated reverse at tied maxima and large offsets in FP64."""

import math

import torch

from tool import evaluate, reverse_tile


def main(reverse=reverse_tile):
    cases = {
        "singleton": [-1000.0],
        "tied partial tile": [1000.0] * 257,
        "tied maxima across tiles": [1000.0] + [995.0] * 255 + [1000.0],
        "large negative offset": [-1000.0 - (i % 17) for i in range(513)],
        "underflow away from maximum": [-1000.0, 1000.0, -1000.0],
    }
    for name, values in cases.items():
        x = torch.tensor(values, dtype=torch.float64, device="cuda")
        shift = max(values)
        weights = [math.exp(v - shift) for v in values]
        total = math.fsum(weights)
        expected = torch.tensor([v / total for v in weights], dtype=torch.float64)
        primal = evaluate(x, gradient=False).item()
        gradient = evaluate(x, gradient=True, reverse=reverse).cpu()
        assert math.isclose(primal, shift + math.log(total), rel_tol=0, abs_tol=2e-12), name
        torch.testing.assert_close(gradient, expected, atol=0, rtol=2e-12, msg=name)
        print(name, len(values), flush=True)


if __name__ == "__main__":
    main()
