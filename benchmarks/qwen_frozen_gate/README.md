# Fine-tuning Qwen3.5 with a frozen RMSNorm scale

During LoRA training, the inputs to Qwen's gated RMSNorm need gradients while its learned scale stays frozen. The released FLA backward partitions rows across multiprocessors, writes partial scale gradients and sums them even when PyTorch will discard the result. A reverse-mode TTIR specialization can still read the scale to compute both input gradients and omit its gradient entirely. This example measures what that saves at one gate and across a complete supervised update. [Qwen model caller](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L389-L402) · [FLA backward](https://github.com/fla-org/flash-linear-attention/blob/6511ea3ecf7c3b390b15391e670d5bdcb657d914/fla/modules/norm/fused_norm_gate.py#L554-L628)

At the shape of a short Qwen3.5-0.8B training batch, the generated derivative cut gated RMSNorm forward plus backward from **9.368 to 5.028 µs** on an RTX 5090. A small edit to the shipped backward reached 4.788 µs. The full optimizer step took about 194 ms either way. **The complete update failed our 2.5% relative L2 agreement threshold even when we ran the original twice.** The whole-model timings below are diagnostic.

| Median time, RTX 5090 | FLA as shipped | TTIR autodiff | FLA with scale gradient skipped | Handwritten 16-row tile |
| --- | ---: | ---: | ---: | ---: |
| Gate backward, 6,304 rows (µs) | 7.596 | 3.240 | 3.200 | 2.896 |
| Gate forward + backward, 6,304 rows (µs) | 9.368 | 5.028 | 4.788 | 4.528 |
| Gate forward + backward, 65,536 rows (µs) | 60.948 | 68.008 | 58.248 | 66.340 |
| GSM8K, 2 × 197 tokens, whole step (ms) | 194.258 | 194.065 | 194.079 | 194.080 |
| No Robots, 1 × 2,274 tokens, whole step (ms) | 329.766 | 329.576 | 329.581 | 329.617 |

The short batch has 16 value heads per token, giving 6,304 rows at each gate. At 65,536 rows the generated forward plus backward took 12% longer than shipped FLA. The plot shows median paired time ratios and the middle 50% of samples across 31 rounds per operator shape and 17 rounds per complete update. The operator timer replays eight calls in a captured CUDA graph. [Operator measurements](results/gates.csv) · [GSM8K steps](results/gsm8k/steps.csv) · [No Robots steps](results/no-robots/steps.csv)

![Gate and optimizer-step time relative to shipped FLA](results/timing.png)

## What the gradients agree on

Every variant uses FLA’s forward. For all 18 gates, we also call the original backward with the same activations and output cotangent as the replacement. The FLA edit produced bitwise-identical input gradients at both sequence lengths. The largest per-tensor relative L2 error of the TTIR gradient was 0.000032 on GSM8K and 0.000042 on No Robots. On random inputs that include zero and near-zero rows, the forward and both input gradients of all four methods were within 0.0018 relative L2 of FP64 PyTorch autograd. [GSM8K gate gradients](results/gsm8k/gate-gradients.csv) · [No Robots gate gradients](results/no-robots/gate-gradients.csv)

Every complete forward produced identical logits and loss from the same starting state. On GSM8K, two runs of the original differed by 3.18% on the AdamW update, compared with 3.06% for TTIR against the original. On No Robots the corresponding errors were 2.91% and 3.06%. Both handwritten controls exceeded 2.5% on both workloads too. The measurements leave the source of the whole-step variation unresolved. [GSM8K quality](results/gsm8k/quality.csv) · [No Robots quality](results/no-robots/quality.csv)

## What runs

We load the released Qwen3.5-0.8B weights. All 18 GatedDeltaNet blocks use the native FLA gate enabled by Transformers 5.5.0. The decoder has rank-eight adapters on its attention and MLP projections, giving 5,411,328 trainable parameters across 372 tensors. ModelScope also uses all-linear LoRA in its published Qwen3.5-35B-A3B training recipe. The measurements here use one GPU and the 0.8B model. PyTorch supplies causal convolution in this environment, and FLA supplies the delta-rule and gated norm operations. [Weights](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) · [Qwen gate call](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L524-L531) · [Training recipe](https://github.com/modelscope/ms-swift/blob/5a8c3850560b3b8507822c70222766739c9dc27b/examples/models/qwen3_5/transformers.sh#L8-L24)

The generated backward differentiates the pinned FLA forward at TTIR with the scale marked constant. Its contiguous 16-row tile gives every element of each input gradient a single writer. The writeback script checks the known argument layout, pointer expressions and masks before replacing the two accumulations with stores to fresh outputs. It removes discarded primal writes and leaves the incoming cotangent available for reuse. The same-schedule FLA control keeps the original autotuned tile, arithmetic and saved inverse RMS, guards the three scale-gradient operations and skips the final reduction. The independent handwritten tile also reads the saved inverse RMS. TTIR recomputes it from the activations. [FLA forward](https://github.com/fla-org/flash-linear-attention/blob/6511ea3ecf7c3b390b15391e670d5bdcb657d914/fla/modules/norm/fused_norm_gate.py#L35-L107)

The GSM8K workload makes one native warm-up update on the first two worked examples and times the next two. The No Robots workload uses the first two single-turn Coding examples with 2,048 to 2,560 tokens under this tokenizer. The first initializes the adapters and Adam moments. The second asks for help debugging a Sudoku generator and has 1,165 supervised answer tokens. Both workloads mask prompts and padding. The timer includes gradient setup, model forward and cross-entropy, backward and fused AdamW. Each round restores the same model and optimizer state before each method and shuffles the order. State restoration, tokenization and compilation happen outside the timer. [GSM8K data](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl) · [No Robots dataset](https://huggingface.co/datasets/HuggingFaceH4/no_robots/tree/e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b)

## Reproduction

From this directory, use the fixed reverse-pipeline frontend at `d3004dd29a`, its reverse-enabled Python Enzyme-JAX binding, the Enzyme-JAX CLI on `PATH`, a CUDA PyTorch build and the pinned FLA source on `PYTHONPATH`. Set `ENZYME_OPT` to the Enzyme-JAX CLI if its executable is outside `PATH`. The downloaded safetensors shard had SHA256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`. [Measured Triton frontend](https://github.com/vimarsh6739/triton/tree/d3004dd29a69a38c5bbff0d4b351617788e8ad8d)

```sh
python -m pip install 'transformers==5.5.0' 'peft==0.18.1' 'accelerate==1.12.0' 'duckdb==1.4.2' einops matplotlib
git clone https://github.com/fla-org/flash-linear-attention /tmp/fla-qwen
git -C /tmp/fla-qwen checkout 6511ea3ecf7c3b390b15391e670d5bdcb657d914
export PYTHONPATH="/tmp/fla-qwen:${PYTHONPATH}"
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir /tmp/qwen35-weights
curl -fLsS https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl -o /tmp/gsm8k-train.jsonl
curl -fLsS https://huggingface.co/datasets/HuggingFaceH4/no_robots/resolve/e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b/data/train_sft-00000-of-00001.parquet -o /tmp/no-robots.parquet

cd benchmarks/qwen_frozen_gate
python compile_gate.py /tmp/fla-qwen/fla/modules/norm/fused_norm_gate.py /tmp/qwen35-ir
python writeback.py /tmp/qwen35-ir/frozen.ttir /tmp/qwen35-ir/fresh.ttir
python train_step.py /tmp/qwen35-weights /tmp/gsm8k-train.jsonl /tmp/qwen35-ir/fresh.ttir /tmp/qwen35-step
python train_step.py /tmp/qwen35-weights /tmp/no-robots.parquet /tmp/qwen35-ir/fresh.ttir /tmp/qwen35-long
python benchmark.py --ttir /tmp/qwen35-ir/fresh.ttir --output /tmp/qwen35-gates.csv
python plot.py /tmp/qwen35-gates.csv /tmp/qwen35-step/steps.csv /tmp/qwen35-long/steps.csv /tmp/qwen35-gates.png
```

The operator check covers input gradients at width 128 in BF16. It compares the output and both input gradients with FP64 autograd, includes all-zero and near-zero activation rows, and checks that the incoming seed survives repeated use. The compile-only path can target SM120 without a GPU. Only the training and timing commands use a GPU.
