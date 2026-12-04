# One-query attention VJP

Each request computes `out = softmax(q * k) @ v` with one scalar query and a fixed row of keys and values. We need the change in the loss with respect to that query. The serving example uses two keys. This benchmark runs 2,048 independent queries at six row widths. [Two-token example](../dflash_replay/README.md)

All four kernels write the primal output, add the seeded VJP to an existing query gradient and clear the output seed. The handwritten kernel evaluates `dq += seed * sum(p * (v - out) * k)`. Each row owns its output and query gradient. Previous AD uses an empty scheduling hook to recover the original reverse pipeline. Default AD calls `autodiff(serve)` with no hooks.

The optional pass detaches the row maximum used to center the softmax before AD. Adding a common shift to finite logits preserves softmax in real arithmetic. Removing this derivative changes floating-point evaluation. The flag requires an Enzyme-JAX build with `detach-triton-softmax-shift` registered.

## RTX 5090 timings

Medians in microseconds for a combined launch with four warps per program.

| Keys per query | Handwritten | Previous AD | Default AD | AD with detached shift |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1.987 | 1.782 | 1.781 | 1.966 |
| 64 | 3.374 | 3.764 | 3.763 | 3.249 |
| 256 | 3.508 | 4.088 | 4.086 | 3.449 |
| 1,024 | 4.825 | 5.365 | 5.361 | 4.861 |
| 4,096 | 12.992 | 17.708 | 17.704 | 16.626 |
| 8,192 | 85.016 | 89.716 | 89.706 | 82.691 |

Previous and default AD produced identical SASS at every measured width. At 4,096 keys the default produced seven TTIR reductions and one atomic, versus four reductions and a directly owned gradient store by hand. The corresponding PTX contains 14 and seven block barriers. The detached variant uses five reductions, ten block barriers and 167 registers per thread, compared with 217 for the default and 120 by hand.

A separate 4,096-key sweep used the same inputs. Eight warps gave the lowest median for every method in this sweep.

![Median time in microseconds versus warps per program at 4,096 keys](results/rtx5090-warps.png)

| Warps | Handwritten | Previous AD | Default AD | AD with detached shift |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 14.147 | 29.371 | 29.347 | 17.078 |
| 4 | 12.989 | 17.656 | 17.657 | 16.716 |
| 8 | 12.424 | 17.307 | 17.313 | 14.253 |
| 16 | 12.724 | 20.070 | 20.069 | 15.995 |

Each CUDA graph contains 32 consecutive launches reusing the same queries and K/V. Each launch has its own output, signed seed and nonzero initial query-gradient buffer. We refill the buffers before each replay and time just the replay with CUDA events. Each round shuffles the order of the kernels. We warm up for at least 250 ms and 15 rounds, then collect 41 rounds. All graph outputs, consumed seeds and accumulated gradients are checked against FP64 PyTorch autograd. The largest absolute query-gradient error over the width sweep was 8.22e-7. These timings cover this FP32 scalar-query kernel.

## Reproduce

Run from the repository root with the fixed reverse-pipeline frontend at `d3004dd29a`, a compiled NVIDIA Triton backend and a reverse-enabled Enzyme-JAX extension on the Python path. [Measured Triton frontend](https://github.com/vimarsh6739/triton/tree/d3004dd29a69a38c5bbff0d4b351617788e8ad8d)

```sh
python benchmarks/dflash_vjp/benchmark.py --detach-shift --csv /tmp/dflash/widths.csv --dump-ir /tmp/dflash/ir
python benchmarks/dflash_vjp/benchmark.py --keys 4096 --warps 2 4 8 16 --detach-shift --csv /tmp/dflash/warps.csv --dump-ir /tmp/dflash/ir
python benchmarks/dflash_vjp/plot.py  # regenerate the figure from the checked-in warp sweep
```

Omit `--detach-shift` to run the handwritten and two default-pipeline comparisons with a binding that has the underlying reverse rules. The recorded environment used frontend `d3004dd29a`, driver 575.57.08, CUDA 12.9, ptxas 12.9.86, PyTorch `2.12.0a0+git0d62256` and Enzyme-JAX `enzyme_call.so` SHA-256 `72451477afb2a5f4cda29409d3e17fa9eb667d62c401fb640f23e9d3cbc2e852`. The CSVs contain each timed replay. Their companion JSON files record errors, instruction counts, register use and code hashes. [Raw measurements](results/)
