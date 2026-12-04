# A two-key draft attention update

`serve` implements attention for a single query and two fixed key/value pairs. The first example runs the same attention in PyTorch to obtain a query gradient, then checks that differentiating `serve` gives the same result. The second example registers the generated backward with PyTorch so calling `loss.backward()` differentiates the serving operation. [Serving and replay](dflash_replay.py) · [Registered backward](dflash_registered_backward.py)

Run these from the repository root with CUDA PyTorch, the reverse-enabled Triton frontend and Enzyme-JAX built with Triton support.

```sh
python benchmarks/dflash_replay/dflash_replay.py
python benchmarks/dflash_replay/dflash_registered_backward.py
```

Both examples check a query gradient of −0.8. For the batched performance comparison and the real upstream windowed kernel, see the [batched VJP](../dflash_vjp/README.md) and [windowed VJP](../dflash_window_vjp/README.md).
