# Differentiate the attention merge used by an EAGLE-3 drafter

During an update, the released Test-Time Speculation fork runs fused attention to write the KV cache, discards its answer, and runs PyTorch attention for the differentiable output. The drafter learns from the larger model as it generates a response. Its Qwen3-8B example fits on one GPU. [Attention call](https://github.com/avinkumarUT/test-time-speculation/blob/bee77c8b469b75762ee829aa07bb846ec9afc682/python/sglang/srt/speculative/eagle_tts.py#L445-L461) · [Authors' launcher](https://github.com/avinkumarUT/test-time-speculation/blob/bee77c8b469b75762ee829aa07bb846ec9afc682/examples/tts/launch_eagle3_qwen3-8b.sh)

We exercised the fork's Triton decode backend on an RTX 5090 using synthetic activations at the draft checkpoint's dimensions (32 query heads, 8 KV heads, head dimension 128). The unmodified grouped kernel and merge agreed with float64 PyTorch attention within 0.22% relative L2 at both 127 and 511 prefix tokens. A server experiment should explicitly select `--speculative-draft-attention-backend triton`. [Checkpoint config](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3/blob/main/config.json)

## What changed at TTIR

The second kernel merges up to four partial attention results. One short Transform schedule unrolls the four iterations **before AD**, preserving the runtime guards for empty splits. The derivative then compiles with no loop or tape allocation and returns gradients for both the partial values and their log-sum-exp weights. [Review the schedule](unroll_splits.mlir)

| Schedule | Result on the same upstream source |
| --- | --- |
| No schedule | Enzyme emits five fixed-size tapes. Triton's parser rejects the first `memref.alloc`. |
| Unroll after AD | The post-AD hook cannot reparse the derivative's tensor-valued memref, so the schedule never runs. |
| Unroll before AD | The GPU executes the reverse merge. Across three cases the maximum absolute FP32 errors against float64 are 2.77e-7 for the partial-value gradient and 1.36e-6 for the log-sum-exp gradient. |

The reverse check covers the merge. Connecting the complete attention backward to the drafter would also require differentiating the grouped first stage, holding historical cache entries constant and routing current-slot gradients back to the current keys and values. End-to-end acceptance length and serving latency are open measurements.

## Reproduce

Use the reverse frontend with its pre/post AD schedule hooks, PyTorch, and an Enzyme-JAX build that registers the Triton passes. From this directory, fetch the pinned kernel and run the two checks. The stand-alone loader supplies SGLang's `is_hip()` platform query when SGLang is absent. [Transform-hook frontend](https://github.com/vimarsh6739/triton/tree/03bead828c7dbf4c6b478449eb27fcab6c8bc352)

```sh
curl -fLo /tmp/eagle3-decode.py https://raw.githubusercontent.com/avinkumarUT/test-time-speculation/bee77c8b469b75762ee829aa07bb846ec9afc682/python/sglang/srt/layers/attention/triton_ops/decode_attention.py
python grouped_decode.py /tmp/eagle3-decode.py
python split_merge.py /tmp/eagle3-decode.py --unroll before --ir scheduled.ttir
```

Use `--unroll none` or `--unroll after` to reproduce the compilation failures. The pinned source has SHA256 `1040f43a9ea579b944aa037b585997f8d7b585d85f459a1b1f420002b4bd092a`.
