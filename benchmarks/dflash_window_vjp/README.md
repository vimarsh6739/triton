# Can we differentiate the DFlash serving kernel?

The Test-Time Speculation fork serves its windowed DFlash draft through `_fwd_kernel_unified` and uses PyTorch SDPA in the LoRA update. This check compiles the serving kernel and asks for `dQ`, with K, V and the page metadata held fixed. It uses the draft’s BF16 head width of 128, four Q heads and one KV head per rank at TP8, and the noncausal 4,096-token window (kernel argument 4095). [Serving kernel](https://github.com/avinkumarUT/test-time-speculation/blob/bee77c8b469b75762ee829aa07bb846ec9afc682/python/sglang/srt/layers/attention/triton_ops/extend_attention.py#L704-L744) · [Window convention](https://github.com/avinkumarUT/test-time-speculation/blob/bee77c8b469b75762ee829aa07bb846ec9afc682/python/sglang/srt/models/dflash.py#L231-L246) · [LoRA replay](https://github.com/avinkumarUT/test-time-speculation/blob/bee77c8b469b75762ee829aa07bb846ec9afc682/python/sglang/srt/speculative/dflash_lora_tts.py#L1745-L1753)

From the repo root, use the fixed reverse-pipeline Triton Python package at `d3004dd29a`, an SM120-capable NVIDIA compiler, PyTorch and Enzyme-JAX with Triton support. The check uses `ASTSource` with the launcher's argument specializations and runs offline with no GPU or model weights. [Measured Triton frontend](https://github.com/vimarsh6739/triton/tree/d3004dd29a69a38c5bbff0d4b351617788e8ad8d)

```sh
curl -fsSL https://raw.githubusercontent.com/avinkumarUT/test-time-speculation/bee77c8b469b75762ee829aa07bb846ec9afc682/python/sglang/srt/layers/attention/triton_ops/extend_attention.py -o /tmp/extend_attention.py
python benchmarks/dflash_window_vjp/check.py /tmp/extend_attention.py --ir-dir /tmp/dflash-ir
```

The script checks the upstream SHA-256. Exit `0` means both kernels compiled. Exit `2` identifies the known reverse tape error. Other compiler failures print their diagnostics. `--ir-dir` is optional.

At `d3004dd29`, the primal compiled to an SM120 cubin. Enzyme emitted a reverse loop and seven tapes. Triton stopped at the first `memref.alloc` when reading that derivative. In `reverse.mlir`, the tape length is `kv_len / 128` rounded down, while the loop includes a final partial tile. At 129 keys the IR writes tape slots 0 and 1 with one slot allocated. This is a static observation. The derivative did not execute.
