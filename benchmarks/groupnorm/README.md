# Run Liger's GroupNorm benchmark with Triton AD

The patch adds two providers to the original Liger driver. Both differentiate the same tiled GroupNorm forward. One requests a pointer VJP. The other requests a tile-value VJP and writes the input gradient directly. Liger supplies the input construction, original PyTorch and Liger layers, shape sweeps, and speed and memory measurements.

From this folder, create a checkout of the measured Liger revision. Use its benchmark dependencies, CUDA PyTorch, and a Triton-enabled Enzyme-JAX build.

```sh
ad_dir="$PWD"
git clone https://github.com/linkedin/Liger-Kernel /tmp/liger-groupnorm
git -C /tmp/liger-groupnorm checkout cc29eda82744aece335c1ca4bd3ace5c9d768048
git -C /tmp/liger-groupnorm apply "$ad_dir/liger.patch"
python -m pip install --no-deps -e /tmp/liger-groupnorm
export PYTHONPATH="$ad_dir:/tmp/liger-groupnorm/src${PYTHONPATH:+:$PYTHONPATH}"
python triton_ad.py
cd /tmp/liger-groupnorm/benchmark
python scripts/benchmark_group_norm.py --help
python scripts/benchmark_group_norm.py
```

The first command after setup checks the outputs and all three gradients against PyTorch FP64. The upstream runner reports forward, backward and full-call timings for each provider. [Original runner](https://github.com/linkedin/Liger-Kernel/blob/cc29eda82744aece335c1ca4bd3ace5c9d768048/benchmark/scripts/benchmark_group_norm.py) · [Earlier paired measurements and hand-scheduled control](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/groupnorm/results/groupnorm-sm120)
