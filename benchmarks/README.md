# Triton AD benchmarks

## Artifact evaluation

Start in `benchmarks/` with a CUDA GPU, CUDA PyTorch, Triton built from this checkout, and a Triton-enabled Enzyme-JAX extension. This evaluates the [reverse AD pipeline at the benchmark revision](../python/triton/experimental/autodiff.py). Workloads that use additional compiler features list their own frontend revisions. [Enzyme-JAX extension build instructions](https://github.com/vimarsh6739/Enzyme-JAX/tree/16fbcf7708393502d86a72c851e047c11554b303#building-from-source)

```sh
run=$(mktemp -d)
git rev-parse HEAD > "$run/revision.txt"
python -m torch.utils.collect_env > "$run/environment.txt"
python saxpy/saxpy.py > "$run/saxpy.ttir" &&
  python saxpy/saxpy.py --steps 3 > "$run/saxpy-time.ttir" &&
  echo "Both gradient checks passed. Outputs in $run"
```

Both [SAXPY runs](saxpy/) check the primal, the gradient with respect to `y`, and consumption of the output seed. The expected gradient is the seed for straight SAXPY and 15 times the seed after three loop iterations. These checks need no dataset or checkpoint.

For a standard AD evaluation, run [GradBench LogSumExp](gradbench_lse/). Its validator checks the primal and gradient against C++ over ten sizes and saves a JSON-lines transcript. For a full model, run the [RoPE-ViT training step](mixed_rope/) and compare the logits and all 176 parameter gradients on the released checkpoint. Keep the transcript or model CSVs alongside the revision and environment for each evaluation.

## Comparing pass placement

Run an existing benchmark once per placement from `benchmarks/`. This example compares AdamW's forward and reverse derivatives on the same inputs.

```sh
run=$(mktemp -d)
for placement in none pre post both; do
  python run_placement.py "$placement" adamw/bench_adamw.py \
    --modes jvp vjp --csv "$run/adamw-$placement.csv"
done
```

Compare `post` with `both` to measure what running the same passes before AD adds.
All four placements retain Triton's ordinary compiler passes.
The [shared helper](test_utils.py) applies the selected placement to public Triton AD calls in the benchmark process. Workloads that invoke an external optimizer supply their own pipeline.

## Workloads

Each folder lists its inputs, run commands, upstream revision and any additional compiler passes it uses.

| Workload | What to run |
| --- | --- |
| Language models | [Qwen3.5 next-token JVP](qwen_gdn_sensitivity/) and [LoRA training with a frozen gate scale](qwen_frozen_gate/). The gate VJP passes, but the whole optimizer update exceeds the benchmark’s error threshold. |
| Vision and audio | [RoPE-ViT training step](mixed_rope/), [iMeanFlow velocity JVP](meanflow_rope/), [HDRNet low-light training](hdrnet/training/) and [Whisper word alignment](whisper_alignment/) |
| Inverse problems and optimization | [M87 closure-phase fit](m87/), [two-depth hologram](hologram/), [MovieLens factorization](movielens/) and [AdamW validation hypergradient](adamw/) |
| Attention | [PyTorch FlexAttention JVP](flex_attention_jvp/), [Triton tutorial Q/K/V backward](attention/) and [EAGLE-3 split-merge backward](eagle3/) |
| Speculative decode controls | [Two-key teaching example](dflash_replay/), [batched query VJP](dflash_vjp/) and [actual DFlash window kernel](dflash_window_vjp/). The window kernel compiles forward. Its reverse still needs loop-tape lowering. |
| Recurrent layers and normalization | [FLA Gated DeltaNet JVP](gated_delta_jvp/), [tile selection](gated_delta_schedule/), [FLA Q/K normalization](fla_norm/), [Liger SwiGLU](liger_swiglu/) and [Liger GroupNorm](groupnorm/) |
| AD comparisons | [GradBench LogSumExp](gradbench_lse/), [softmax scheduling and numerical error](ttir_study/) and [source size versus runtime](code_comparison/) |

Generate measurements locally and pass those files to the plotting scripts. The [FiveK input manifest](hdrnet/training/fivek/sources.csv) lists dataset splits and file checksums.
