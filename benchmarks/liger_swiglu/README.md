# Liger SwiGLU backward

The [original Liger SwiGLU](https://github.com/linkedin/Liger-Kernel/blob/cc29eda82744aece335c1ca4bd3ace5c9d768048/src/liger_kernel/ops/swiglu.py) supplies the forward kernels, launch settings, handwritten baseline and MLP. `GeneratedSwiGLU.backward` differentiates the selected upstream kernel. `--mlp` runs the upstream model with the generated operation and checks its parameter pullback.

Run from this folder with CUDA PyTorch, Triton AD and its Enzyme-JAX extension.

```sh
git clone https://github.com/linkedin/Liger-Kernel.git /tmp/Liger-Kernel
git -C /tmp/Liger-Kernel checkout cc29eda82744aece335c1ca4bd3ace5c9d768048
export PYTHONPATH="/tmp/Liger-Kernel/src:${PYTHONPATH}"
python liger_swiglu.py --mlp
python liger_swiglu.py --production-only
```

For the writeback ablation, install the JAX MLIR bindings and set `ENZYME_OPT` to an Enzyme-JAX optimizer with the [discard-output pass](https://github.com/vimarsh6739/Enzyme-JAX/pull/6). The stable sigmoid check also requires the synchronized seed-read rule in that executable. The default allocates fresh gradient buffers. The `donate` control consumes its input storage. The supplemental checks exercise ownership, repeated backward, peak memory and FP32 sigmoid tails. The [Lean proof](LigerAddresses.lean) covers address uniqueness.

```sh
export ENZYME_OPT=/path/to/enzymexlamlir-discard-sync-opt
python liger_swiglu.py --production-only --modes discard read_seed overwrite donate > /tmp/liger-summary.csv
python checks.py /tmp/liger-checks
python plot.py /tmp/liger-summary.csv /tmp/liger-checks/backward-memory.csv /tmp/liger.png
```

[Archived measurements and reproduction details](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/liger_swiglu/results)
