# FlexAttention JVP for a fixed text prompt

NVIDIA rCM differentiates Wan cross-attention along a video direction. The query changes while the prompt keys and values stay fixed. In [make_jvp](flex_jvp.py), mark K and V constant and differentiate the actual Triton forward emitted by PyTorch. The adapter uses private Inductor APIs. The comparison runs rCM's pinned handwritten JVP, a hand specialization for the same active inputs, and dense PyTorch. [rCM caller](https://github.com/NVlabs/rcm/blob/ed3cb14dd936f92cdc9f9381af7369991509b41f/rcm/networks/wan2pt1_jvp.py#L360-L386)

Run from this directory with CUDA PyTorch, Triton AD and a matching Enzyme-JAX extension. The recorded run used PyTorch `0d62256a2b`. Select tiles on a separate seed with `tune.py`. The main runner checks the attention result and tangent against FP64 before timing them. Use `--cases softcap` to exercise libdevice tanh with [the derivative rule](https://github.com/vimarsh6739/Enzyme-JAX/pull/7).

```sh
git clone https://github.com/NVlabs/rcm.git /tmp/rcm
git -C /tmp/rcm checkout ed3cb14dd936f92cdc9f9381af7369991509b41f
python probe.py
python tune.py /tmp/flex-tiles.csv
TRITON_CACHE_AUTOTUNING=1 python benchmark.py --rcm /tmp/rcm --output /tmp/flex-results
python code_comparison.py --rcm /tmp/rcm --results /tmp/flex-results --plot /tmp/flex-code.png
```

[Archived run, timings and original report](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/flex_attention_jvp).
