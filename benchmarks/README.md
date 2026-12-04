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

Each workload's `compare.py` supplies its inputs, original implementation, generated derivatives and correctness checks. Run the shared driver from `benchmarks/` for the whole suite, or from an individual benchmark folder for that workload. Use a new output path each time.

```sh
python run_placement.py saxpy ttir_study --output /tmp/triton-ad-smoke
python run_placement.py --assets /path/to/assets.json --output /tmp/triton-ad-full
```

The driver runs the original code and each of four derivatives in separate processes. `none` differentiates with the ordinary Triton frontend. `pre` adds the TTIR optimizer before differentiation, `post` runs it on the extracted derivative, and `both` does both. Every derivative uses the same inputs and output seeds as its comparison. Some upstream inference kernels expose only a forward pass. Their rows name the reference used for the matching derivative.

`table.md` lists the median times for each workload and scope in microseconds. `measurements.csv` includes the implementation, correctness status and details. Each process also has a log and its original workload outputs. Run `python run_placement.py --summarize --output /tmp/triton-ad-full` to rebuild this table using an existing local run. A subset of placements can be requested with `--variants original post both`.

Follow each folder's setup instructions for the released weights, upstream checkouts, extensions and data. Supply their locations in a JSON file keyed by folder. The optional `shared` object provides common asset names. If two upstream programs need different Python dependencies, supply their environment overrides in `environment`, keyed by folder (for example a `PYTHONPATH` for RoPE-ViT). This example supplies two datasets and the GradBench checkout.

```json
{
  "shared": {"movielens_100k": "/data/ml-100k.zip"},
  "adamw": {"optdigits": "/data/optdigits.tra"},
  "gradbench_lse": {"gradbench": "/src/gradbench"}
}
```

| Folder | Asset keys |
| --- | --- |
| `adamw` | `optdigits` |
| `movielens`, `code_comparison` | `movielens_100k` |
| `hdrnet` | `hdrnet_checkpoint`, `hdrnet_lol`, `hdrnet_fivek` |
| `whisper_alignment` | `whisper_audio`, `whisper_weights`, `whisper_hf_model` |
| `m87` | `m87_uvfits` |
| `eagle3`, `dflash_window_vjp` | `source` (the pinned upstream Python file for that folder) |
| `qwen_frozen_gate` | `source`, `opt`, `weights`, `gsm8k`, `no_robots` |
| `fla_norm`, `liger_swiglu` | `opt` (the workload's Enzyme optimizer executable) |
| `flex_attention_jvp`, `gated_delta_jvp`, `gradbench_lse` | `rcm`, `fla`, `gradbench`, respectively |
| `qwen_gdn_sensitivity` | `qwen_weights` |
| `meanflow_rope` | `imeanflow`, `imeanflow_checkpoint` |
| `mixed_rope` | `rope_vit`, `rope_checkpoint`, `rope_image` |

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
