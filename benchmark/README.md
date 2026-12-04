# Forward-mode checks for the Triton tutorials

Each script launches a JVP of a kernel from the matching python/tutorials file and checks its primal and tangent against PyTorch. The scripts use fixed launch configurations for the autotuned kernels. The tutorial examples and timing sweeps still run when invoked directly.

Use CUDA PyTorch, a built Triton AD frontend, and its matching Triton-enabled Enzyme-JAX extension. Run from the repository root.

```sh
python benchmark/01-vector-add.py
python benchmark/02-fused-softmax.py
python benchmark/03-matrix-multiplication.py
python benchmark/04-low-memory-dropout.py
python benchmark/05-layer-norm.py
python benchmark/06-fused-attention.py
```

The [workload benchmarks](../benchmarks/) exercise differentiated kernels in their application or upstream benchmark harness.
