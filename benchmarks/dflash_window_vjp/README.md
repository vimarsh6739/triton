# DFlash windowed decode compiler check

Compile the fork's actual [windowed Triton kernel](https://github.com/avinkumarUT/test-time-speculation/blob/bee77c8b469b75762ee829aa07bb846ec9afc682/python/sglang/srt/layers/attention/triton_ops/extend_attention.py#L704-L744) and request a query-only VJP. The 4,096-token window and head sizes match its TP8 serving path. This offline compiler check does not require a GPU or checkpoint.

With CUDA PyTorch, the [fixed reverse frontend](https://github.com/vimarsh6739/triton/tree/d3004dd29a69a38c5bbff0d4b351617788e8ad8d), Enzyme-JAX and an SM120-capable compiler, run from the repository root.

```sh
curl -fsSL https://raw.githubusercontent.com/avinkumarUT/test-time-speculation/bee77c8b469b75762ee829aa07bb846ec9afc682/python/sglang/srt/layers/attention/triton_ops/extend_attention.py -o /tmp/extend_attention.py
python benchmarks/dflash_window_vjp/check.py /tmp/extend_attention.py --ir-dir /tmp/dflash-ir
```

The checked-in source hash identifies the upstream kernel. An exit code of 0 means both stages compiled. Exit 2 reports the known reverse tape allocation error. The pinned build compiles the forward only. [Archived measurements and reproduction details](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/dflash_window_vjp/README.md)
