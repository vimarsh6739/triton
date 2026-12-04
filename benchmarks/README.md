# Triton AD benchmarks

Start with [reverse-mode SAXPY](saxpy/). Both examples print the TTIR they execute. To review an upstream integration, open [the GroupNorm patch](groupnorm/liger.patch). It adds two AD providers to Liger's own benchmark driver.

Each folder lists its upstream revision, inputs and run commands where applicable. Use the Triton AD frontend with a compatible Triton-enabled Enzyme-JAX build. Some comparisons use additional compiler passes named in their READMEs.

| Workload | What to run |
| --- | --- |
| Language models | [Qwen3.5 next-token JVP](qwen_gdn_sensitivity/) and [LoRA training with a frozen gate scale](qwen_frozen_gate/). The gate VJP passes, but the whole optimizer update exceeds the benchmark’s error threshold. |
| Vision and audio | [RoPE-ViT training step](mixed_rope/), [iMeanFlow velocity JVP](meanflow_rope/), [HDRNet low-light training](hdrnet/training/) and [Whisper word alignment](whisper_alignment/) |
| Inverse problems and optimization | [M87 closure-phase fit](m87/), [two-depth hologram](hologram/), [MovieLens factorization](movielens/) and [AdamW validation hypergradient](adamw/) |
| Attention | [PyTorch FlexAttention JVP](flex_attention_jvp/), [Triton tutorial Q/K/V backward](attention/) and [EAGLE-3 split-merge backward](eagle3/) |
| Speculative decode controls | [Two-key teaching example](dflash_replay/), [batched query VJP](dflash_vjp/) and [actual DFlash window kernel](dflash_window_vjp/). The window kernel compiles forward. Its reverse still needs loop-tape lowering. |
| Recurrent layers and normalization | [FLA Gated DeltaNet JVP](gated_delta_jvp/), [tile selection](gated_delta_schedule/), [FLA Q/K normalization](fla_norm/), [Liger SwiGLU](liger_swiglu/) and [Liger GroupNorm](groupnorm/) |
| AD comparisons | [GradBench LogSumExp](gradbench_lse/), [softmax scheduling and numerical error](ttir_study/), [source size versus runtime](code_comparison/) and [JVPs of the six original Triton tutorials](../benchmark/) |

The workload READMEs link earlier measurements where available. [Benchmark sources, raw runs and figures before cleanup](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks).
