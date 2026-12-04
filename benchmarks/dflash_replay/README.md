# Two-key draft attention

Run `python benchmarks/dflash_replay/dflash_replay.py` with CUDA PyTorch, Triton AD and Enzyme-JAX. One scalar query attends to two fixed keys and values. The example registers the generated query VJP as the gradient of the serving operation, compares `loss.backward()` with a PyTorch replay and makes one update toward the verifier's prediction. The expected gradient is −0.8.

[Batch and schedule benchmark](../dflash_vjp/README.md) · [Upstream DFlash window kernel](../dflash_window_vjp/README.md)
