# Compare source lines and GPU time

Make a Gradient Halide-style figure for three operators. Each example times the actual code shown in the figure, checks it against a reference and shares the primal between handwritten and generated derivatives. Keep fresh timing data outside the checkout. [Gradient Halide figure](https://people.csail.mit.edu/tzumao/gradient_halide/code_comparison.jpg)

Use CUDA PyTorch, Triton with forward and reverse AD, its matching Enzyme-JAX extension, and Matplotlib. GroupNorm uses Liger's published implementation as a third control. Run from this folder.

```sh
git clone https://github.com/linkedin/Liger-Kernel /tmp/liger-groupnorm
git -C /tmp/liger-groupnorm checkout cc29eda82744aece335c1ca4bd3ace5c9d768048
python -m pip install --no-deps -e /tmp/liger-groupnorm
export PYTHONPATH="/tmp/liger-groupnorm/src${PYTHONPATH:+:$PYTHONPATH}"
curl -fLsS https://files.grouplens.org/datasets/movielens/ml-100k.zip -o /tmp/ml-100k.zip
run=/tmp/triton-code-comparison
python -m adamw.bench --output "$run/adamw"
python groupnorm/benchmark.py --output "$run/groupnorm"
python movielens/bench.py /tmp/ml-100k.zip "$run/movielens" --scope batch
python movielens/bench.py /tmp/ml-100k.zip "$run/movielens" --scope kernel
python plot.py --results "$run" --output "$run/figures"
```

The figure counts source lines with code, including each method's shared code. The harness, data loader and reference calculations are excluded. CUDA graph timings cover one operator. MovieLens also reports minibatch preparation. AdamW reports the JVP and VJP separately. [Original measurements, figures and ablations](https://github.com/vimarsh6739/triton/tree/d3bff09221c5e31b155bbc14c6b0cd827baaa7e0/benchmarks/code_comparison)
