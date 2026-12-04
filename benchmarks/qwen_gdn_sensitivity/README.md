# Which next-token scores change when you edit one token?

For “The capital of Italy is”, take the input embedding for Italy and move it slightly toward the embedding for Spain. One forward-mode derivative gives the local change in all 248,320 next-token logits. This uses the released Qwen3.5-0.8B text decoder and the learned embeddings of actual tokens. We repeat the experiment for France → Japan and Germany → China. All six prompts are five tokens long and each pair differs at exactly one position. [Checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)

All three GPU paths run the same 24 decoder layers, eager softmax attention and vocabulary projection. Inside each of the 18 Gated DeltaNet layers we apply Qwen's Q/K normalization with its derivative, then route the five input tangents through the selected recurrence. Triton AD differentiates FLA's recurrent forward, the handwritten recurrence uses the same tile, and the FLA contributor's chunked JVP uses its default precision and launch settings. The reference runs the Hugging Face PyTorch recurrence and PyTorch forward AD through the entire network. [Qwen call site](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L488-L509) · [Reference recurrence](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L311-L352) · [FLA user request](https://github.com/fla-org/flash-linear-attention/issues/1783) · [FLA chunked JVP](https://github.com/fla-org/flash-linear-attention/pull/1784) · [Operator benchmark](../gated_delta_jvp/README.md)

## What the full model predicts

The native PyTorch reference gives a local slope of −1.10 for Rome and +1.90 for Madrid in the Italy → Spain direction. At the full replacement, the Rome logit changes from 15.58 to 9.59 and Madrid from 9.43 to 14.67. The dashed segments show the native JVP at the original prompt; the solid curves are actual model predictions at five interpolation points. In the native France → Japan calculation, the Paris logit initially rises slightly (+0.15) but the full edit lowers it from 14.87 to 8.54. [Answer logits and slopes](results/scores.csv) · [Interpolation samples](results/interpolation.csv)

![Italy to Spain embedding interpolation and full model latency](results/summary.png)

## Full-model measurements

| RTX 5090, FP32, one direction | FLA chunked JVP | Handwritten recurrence | Triton AD recurrence |
| --- | ---: | ---: | ---: |
| Whole-model CUDA graph | 14.789 ms | 13.844 ms | 13.857 ms |
| Eager host wall time | 85.556 ms | 76.201 ms | 78.667 ms |
| Largest relative L2 error in the full logit tangent | 0.00628 | 0.00000176 | 0.00000117 |

The generated recurrence was faster than the FLA contributor's chunked JVP in all 27 paired graph rounds (median speed ratio 1.067×). It matched the handwritten recurrence within 0.1% at the pooled median. This measures a single direction on a five-token prefix. The operator benchmark also measures contexts through 2,048 tokens and shows where the chunked algorithm pulls ahead. The FLA comparator uses its default TF32 dot precision; the recurrent kernels use FP32 arithmetic. [Raw timings](results/timings.csv) · [Full-logit validation](results/checks.csv) · [Operator scaling](../gated_delta_jvp/README.md)

Centered differences at steps 0.02, 0.005 and 0.001 independently check the native whole-network JVP. At 0.005 their relative L2 errors ranged from 0.000325 to 0.000485 across the three prompts. Each CUDA graph output matched a fresh eager run for its method. We time nine randomized method orders per prompt. Graph times use CUDA events over three replays per round. Eager times include dispatch and device synchronization. The static causal mask is computed once for this unpadded fixed shape and shared by all methods. [Finite differences](results/differences.csv)

## Reproduce

Follow the operator benchmark's setup for FLA commit `3f643e7d`, Triton with `fwddiff` and the matching Enzyme-JAX extension. Install Transformers 5.5.0, its tokenizer, Accelerate and Matplotlib in that environment. Use CUDA PyTorch with FP32 support.

```sh
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir /tmp/qwen35-weights
cd benchmarks/qwen_gdn_sensitivity
python benchmark.py /tmp/qwen35-weights /tmp/qwen-gdn-results --cuda-graphs
python plot.py /tmp/qwen-gdn-results /tmp/qwen-gdn-results/summary.png
# Optional whole-graph Inductor control, with its own output directory
python benchmark.py /tmp/qwen35-weights /tmp/qwen-gdn-inductor --compile-native --cuda-graphs
```

A new run also writes the individual answer-token slopes for each measured method in `method_slopes.csv`. The archived run saved the individual slopes of the native reference and whole-vector error for each method. The optional `--compile-native` control compiles the full native PyTorch decoder JVP with `fullgraph=True`. GPU Inductor timing is unmeasured. In two fresh CPU processes on France → Japan, the compiled Inductor output failed the numerical check before timing. The primal relative errors were 0.873 and 0.850; the JVP relative errors were 492 and 2,469. Dynamo's `eager` and `aot_eager` backends reproduced both native outputs exactly. The cause of the CPU Inductor discrepancy remains open. [CPU control results](results/compiled-native-cpu.csv)

Reproduce the CPU check with `--device cpu --compile-native --cases 1 --rounds 0`. Select `--compile-backend eager` or `--compile-backend aot_eager` for the graph-capture controls.

The released weight shard has SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. The frozen weights are evaluated in FP32. Every run begins with an empty recurrent state. Position IDs are ordinary text positions. The sequence is unpadded, batch size is one and the KV cache is disabled. PyTorch supplies the causal convolution and gated RMS normalization so all methods differentiate those operations identically. Only the language tower and its tied output projection run. Inputs, tokenization and model loading are outside the timers.
