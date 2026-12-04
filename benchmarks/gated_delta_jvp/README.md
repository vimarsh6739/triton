# A directional derivative for Gated DeltaNet

A Flash Linear Attention user wants the change in a trained Gated DeltaNet layer's output when its queries, keys, values, decay and update gate all change together. They mention Qwen3.5 as an example. The library's chunked custom autograd function has a backward but lacks this JVP. Their proposed solution reuses the chunked forward kernels and adds Triton rules for three parts of the tangent calculation. [Feature request](https://github.com/fla-org/flash-linear-attention/issues/1783) · [Contributor's JVP](https://github.com/fla-org/flash-linear-attention/pull/1784)

FLA already ships a second, recurrent Triton forward for the same mathematics. Its layer selects that implementation for short sequences during evaluation with gradients disabled. In `kernels.py`, a thin adapter fixes the optional arguments and calls this existing forward. `fwddiff(recurrence)` differentiates the resulting TTIR, including the time loop. A hand-differentiated recurrence uses the same tile, precision and launch grid as a control. [FLA's dispatch](https://github.com/fla-org/flash-linear-attention/blob/3f643e7d103665743613e442d04a0e3c5d0a36b2/fla/layers/gated_deltanet.py#L227-L234) · [Recurrent forward](https://github.com/fla-org/flash-linear-attention/blob/3f643e7d103665743613e442d04a0e3c5d0a36b2/fla/ops/gated_delta_rule/fused_recurrent.py) · [AD and hand control](kernels.py)

Each measurement produces the output and all requested directional derivatives. The workload uses batch one, 16 heads, 128 key/value channels, FP32, zero initial state and dense equal-length sequences. Inputs follow the contributor's seeded synthetic benchmark. The generated recurrence launches once per direction. The contributor's optimized chunked JVP parallelizes directions and reuses primal work. The harness measures the operator in isolation. [Contributor's benchmark](https://github.com/fla-org/flash-linear-attention/blob/3f643e7d103665743613e442d04a0e3c5d0a36b2/benchmarks/ops/benchmark_gdn_jvp.py)

## Measured crossover

Median microseconds on one RTX 5090. The generated recurrence beat the contributor's chunked kernel in all 11 paired rounds at lengths 16 and 64. The chunked kernel won all rounds at lengths 256 and 2048.

| Tokens | Directions | Generated recurrent | Handwritten recurrent | Handwritten chunked | Compiled PyTorch chunked |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 1 | 10.75 | 10.50 | 59.39 | 176.13 |
| 64 | 1 | 36.86 | 36.86 | 77.82 | 172.03 |
| 256 | 1 | 141.31 | 141.31 | 120.83 | — |
| 2048 | 1 | 1991.17 | 1785.22 | 779.78 | — |
| 2048 | 8 | 15997.57 | 14301.31 | 3872.64 | — |

The short-sequence advantage comes from differentiating a suitable existing schedule. Writing the recurrent derivative by hand gives essentially the same short-sequence timing. At the contributor's published 2048-token, eight-direction shape, their chunked design is **4.13× faster** than the generated recurrence. Across both seeds and all five workloads the generated JVP's maximum relative L2 error was 1.13 × 10⁻⁷. The handwritten chunked JVP uses the contributor's default TF32 tensor-core math and its maximum error was 1.52 × 10⁻³. PyTorch's compiled comparison uses its default FP32 matmul precision. [Checks and timings](results/)

![Median value and JVP latency by sequence length and tangent count](results/latency.png)

## Reproduce

Use the Triton AD frontend at `03bead828c` and a compatible Enzyme-JAX extension. These measurements use Enzyme-AD 0.0.10, CUDA 12.9 and CUDA PyTorch. Install the dependencies of the pinned Flash Linear Attention release and use the contributor's sources for every comparison.

```sh
git clone https://github.com/fla-org/flash-linear-attention /tmp/fla-jvp
git -C /tmp/fla-jvp fetch origin pull/1784/head
git -C /tmp/fla-jvp checkout 3f643e7d103665743613e442d04a0e3c5d0a36b2
export PYTHONPATH="/tmp/fla-jvp${PYTHONPATH:+:$PYTHONPATH}"
cd benchmarks/gated_delta_jvp
for t in 16 64; do
    python benchmark.py --fla /tmp/fla-jvp --length "$t" --torch-compiled --output results
done
for t in 256 2048; do
    python benchmark.py --fla /tmp/fla-jvp --length "$t" --output results
done
python benchmark.py --fla /tmp/fla-jvp --length 2048 --directions 8 --output results
python plot.py results latency.png
```

Two seeds check the output and JVP separately against FP64. Lengths up to 64 use PyTorch forward AD on the scalar-time recurrence. Longer lengths use FLA's chunked FP64 reference. Timings use the second seed and 11 paired rounds in shuffled order. Each timing averages eight CUDA graph replays after two warmups. Setup, compilation and graph capture fall outside the timed region. [Runner](benchmark.py) · [Raw samples](results/)
