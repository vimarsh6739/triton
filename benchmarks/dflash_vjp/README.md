# Batched one-query attention VJP

The [two-key example](../dflash_replay/) scales to 2,048 independent scalar queries with fixed keys and values. Compare the generated Triton backward and its handwritten counterpart using identical seeded, nonzero gradient buffers. Both outputs and accumulated gradients are checked against FP64 PyTorch.

From the repository root with CUDA PyTorch, Enzyme-JAX and the [fixed reverse pipeline](https://github.com/vimarsh6739/triton/tree/d3004dd29a69a38c5bbff0d4b351617788e8ad8d):

```sh
python benchmarks/dflash_vjp/benchmark.py --csv /tmp/dflash/widths.csv
python benchmarks/dflash_vjp/benchmark.py --keys 4096 --warps 2 4 8 16 --csv /tmp/dflash/warps.csv
python benchmarks/dflash_vjp/plot.py /tmp/dflash/warps.csv /tmp/dflash/warps.png
```

`--detach-shift` adds the optional Enzyme-JAX softmax-shift pass. `--dump-ir DIR` saves the generated code. The [upstream windowed DFlash kernel](../dflash_window_vjp/) is a separate compiler reproducer. [Archived measurements and original reproduction commands](https://github.com/vimarsh6739/triton/tree/d3bff09221c5e31b155bbc14c6b0cd827baaa7e0/benchmarks/dflash_vjp/results)
