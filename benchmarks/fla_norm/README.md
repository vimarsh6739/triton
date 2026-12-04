# Q/K normalization in Flash Linear Attention

Run the original [chunk Kimi Delta Attention](https://github.com/fla-org/flash-linear-attention/tree/6511ea3ecf7c3b390b15391e670d5bdcb657d914/fla/ops/kda) with FLA's built-in Q/K normalization, then with the paired normalized tensors and generated pullback. [kda.py](kda.py) checks the output and all five input gradients on the same inputs. [bench.py](bench.py) times the normalization methods in isolation, including direct AD of the upstream kernel.

Run from this folder with CUDA PyTorch, Triton AD, the compatible Enzyme-JAX extension, `enzymexlamlir-opt` on PATH and JAX MLIR bindings.

```sh
git clone https://github.com/fla-org/flash-linear-attention.git /tmp/fla-kda
git -C /tmp/fla-kda checkout 6511ea3ecf7c3b390b15391e670d5bdcb657d914
python -m pip install einops 'transformers>=5.6.2,<6'
export PYTHONPATH="/tmp/fla-kda:${PYTHONPATH}"
export FLA_CACHE_MODE=disabled
python kda.py --output /tmp/fla-kda.csv
python bench.py --output /tmp/fla-qk
python plot.py /tmp/fla-qk/timings.csv /tmp/fla-qk.png
```

`python -m pytest test_fold.py` checks the finite-input specialization’s zero-sum matcher. [Archived measurements and reproduction details](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/fla_norm/results/fla-qk)
