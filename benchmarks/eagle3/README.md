# EAGLE-3 decode and merge

The [upstream drafter](https://github.com/avinkumarUT/test-time-speculation/blob/bee77c8b469b75762ee829aa07bb846ec9afc682/python/sglang/srt/speculative/eagle_tts.py#L445-L461) runs fused attention for the KV cache and replays attention in PyTorch for a gradient. This benchmark calls the original grouped decode on synthetic Qwen3-8B drafter shapes. It then differentiates the upstream split merge with respect to its partial values and log-sum-exp weights, checking against FP64 PyTorch. This covers the merge; the grouped first stage runs forward only.

From this folder, use CUDA PyTorch, Enzyme-JAX and the [Triton AD Transform hooks](https://github.com/vimarsh6739/triton/tree/03bead828c7dbf4c6b478449eb27fcab6c8bc352).

```sh
curl -fLo /tmp/eagle3-decode.py https://raw.githubusercontent.com/avinkumarUT/test-time-speculation/bee77c8b469b75762ee829aa07bb846ec9afc682/python/sglang/srt/layers/attention/triton_ops/decode_attention.py
python decode.py /tmp/eagle3-decode.py
```

The default schedule unrolls the split loop before AD. Use `--unroll after` or `--unroll none` to reproduce the tape limitation on the pinned build. `--ir FILE` saves the derivative TTIR. [Archived measurements and reproduction details](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/eagle3/README.md)
