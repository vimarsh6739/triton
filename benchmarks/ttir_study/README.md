# Softmax before and after AD

Use one Triton softmax to compare differentiating the row maximum, detaching it before AD, and centering the incoming derivative seed. The runner checks each JVP and VJP against FP64, chooses a schedule on calibration rows, then evaluates and replays it on new rows.

Run from this folder with CUDA PyTorch, Triton AD, and an Enzyme-JAX optimizer built with the softmax-shift and synchronized seed-read passes. Set OPT to its executable.

```sh
python softmax.py --opt "$OPT" --pivot-seed --max-common-error 1e-5 --output /tmp/softmax-run
python softmax.py --opt "$OPT" --pivot-seed --max-common-error 1e-5 --holdout-rows 1536 --replay /tmp/softmax-run/cache.json --output /tmp/softmax-replay
python centered/validate.py /tmp/softmax-run /tmp/softmax-run/seed-regimes.csv --pivot-seed
python centered/plot.py /tmp/softmax-run /tmp/softmax-run/errors.png
python plot.py --softmax /tmp/softmax-run/timings.csv --output /tmp/softmax-run
python cross_compile.py /tmp/softmax-run/cols-127/*.ttir --output /tmp/softmax-binaries
```

`cross_compile.py` needs both Triton backends and llvm-readobj. The two .smt2 files check the seed and shift identities with Z3. Run `python scheduled_softmax.py` to compare the two pre-AD schedules through the public `pass_pipeline` option. The Enzyme-JAX Python bindings must include `detach-triton-softmax-shift`. The optional artifact comparison uses `python replay_prior.py UPSTREAM_CHECKOUT "$OPT" add 2d_dot` on [this upstream revision](https://github.com/IaroslavElistratov/triton-autodiff/tree/d8b850a082cc2b2da28364ad66e4ba81aa66b9fa).

[Original schedules and compiler builds, full study, data and figures](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/ttir_study)
