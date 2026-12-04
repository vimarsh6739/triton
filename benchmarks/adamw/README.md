# AdamW

Differentiate one fused AdamW update at step 32. The operator benchmark checks the primal, JVP and VJP against PyTorch's functional AdamW in FP64. The application trains a digit classifier with PyTorch AdamW, then uses the Triton pullback to differentiate validation loss with respect to 128 training-example weights.

With a Triton-enabled Enzyme-JAX build and CUDA PyTorch, run from this folder.

```sh
python bench_adamw.py --modes primal jvp vjp vjp_g --csv /tmp/adamw/sweep.csv
python plot_adamw.py /tmp/adamw
curl -fLsS https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra -o /tmp/optdigits.tra
python adamw_reweight.py /tmp/optdigits.tra --csv /tmp/adamw/digits.csv
```

For the LLVM comparison, emit a fresh primal with `bench_adamw.py --modes primal --sizes 1023 --blocks 256 --warps 4 --csv /tmp/adamw/primal.csv --ir-dir /tmp/adamw/ir`. Pass its .ll file to `llvm-ad/probe.py --primal FILE --opt OPT --plugin LLVM_ENZYME --output /tmp/adamw/llvm`. The probe also exercises two minimal load controls.

[Recorded timings, gradient checks and prior figures](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/adamw/results/adamw-sm120)
