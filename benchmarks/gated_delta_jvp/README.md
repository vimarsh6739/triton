# Gated DeltaNet JVP

[kernels.py](kernels.py) passes Flash Linear Attention's own recurrent forward to `fwddiff`. The benchmark returns the output and its JVP through Q, K, V, log-decay and beta. It compares the [upstream chunked JVP](https://github.com/fla-org/flash-linear-attention/pull/1784), a handwritten recurrence with the same schedule and, at short lengths, the contributor's compiled PyTorch comparison.

Use CUDA PyTorch, Triton AD, its matching Enzyme-JAX extension and FLA's dependencies. The test uses batch one, 16 heads, 128 channels and zero initial state. Two seeds are checked against FP64 before timing.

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

[Archived run, timings and original report](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/gated_delta_jvp).
