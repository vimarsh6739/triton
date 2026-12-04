# A JVP for the Triton forward that PyTorch FlexAttention emits

NVIDIA's rCM video-distillation trainer asks how the denoiser output changes as the input video and its noise time change. In each Wan text cross-attention layer, the video produces the query and the fixed prompt produces the keys and values. The training code passes three tangent tensors to its handwritten attention JVP. Two hold zeros. The benchmark replays that operator with random BF16 inputs and checks the primal and directional derivative against FP64. [Training step](https://github.com/NVlabs/rcm/blob/ed3cb14dd936f92cdc9f9381af7369991509b41f/rcm/models/t2v_model_distill_rcm.py#L391-L406) · [Cross-attention caller](https://github.com/NVlabs/rcm/blob/ed3cb14dd936f92cdc9f9381af7369991509b41f/rcm/networks/wan2pt1_jvp.py#L360-L386) · [rCM paper, Appendix A](https://openreview.net/pdf?id=2uNlM353RI)

Start with [make_jvp](flex_jvp.py). PyTorch has already emitted the tiled softmax and the user's score modifier. Enzyme differentiates that kernel. For the video direction, `q` carries a tangent and `k` and `v` are marked constant.

```python
kernel = emitted_kernel(q, k, v, tile=(64, 32))
launch, (output, doutput), _ = make_jvp(kernel, (q, k, v), (dq, None, None))
launch()
```

The adapter uses private Inductor APIs to recover the actual forward kernel, launch grid, allocation layout and mask buffers. It checks the wrapper ABI before passing these to `triton.experimental.fwddiff`. It currently supports the measured dense block masks and score callbacks with no captured tensors. [PyTorch lowering](https://github.com/pytorch/pytorch/blob/0d62256a2b23365f8e1604297eb23a6545102aa8/torch/_inductor/kernel/flex/flex_attention.py#L109-L176) · [FlexAttention JVP feature request](https://github.com/pytorch/pytorch/issues/154332)

## Where the implementations differ

Look at the two `tl.dot` operations in rCM's tangent score and the `tl.dot(p, tv, A_i)` accumulation. For a fixed prompt the `q·dk` and `p·dv` terms vanish. On one 1,560-query slice both zero buffers total 3 MiB and those two dense matrix products account for 4.91 GFLOPs. The emitted TTIR contains six dot operations when all three directions are explicit and four when only the query direction is active. The benchmark also measures an independent handwritten control that removes the same two products from rCM. [Original rCM kernel](https://github.com/NVlabs/rcm/blob/ed3cb14dd936f92cdc9f9381af7369991509b41f/rcm/utils/flash_attention_jvp_triton.py#L185-L218) · [Changes for the specialized controls](rcm_control.py)

The complete rCM dense forward and JVP kernel plus its autotune configuration contain **94** nonblank, non-comment Python lines. The entire adapter here, including private API integration, validation, allocation and launch, contains **64**. The existing implementations of FlexAttention, Triton, Enzyme and PyTorch, the separate reverse pass, and the benchmark harness sit outside both counts. A programmer starting from FlexAttention can reuse the same adapter for a new score callback. NVIDIA's Cosmos-Predict2.5 world-model code also maintains a handwritten fused attention JVP. [Counting script](code_comparison.py) · [Cosmos implementation](https://github.com/nvidia-cosmos/cosmos-predict2.5/blob/a2c298b0a3df3778b973fe65e9e58877b292d8a7/cosmos_predict2/_src/predict2/utils/flash_attention_jvp_triton.py)

## What ran on the RTX 5090

| Wan video queries | Generated, JVP tile | Generated, primal tile | rCM as shipped | rCM, fixed text specialization | Compiled dense PyTorch |
|---:|---:|---:|---:|---:|---:|
| 1,560 | 59.61 µs | 91.57 µs | 88.38 µs | 61.34 µs | 423.06 µs |
| 6,240 | 231.77 µs | 291.28 µs | 337.43 µs | 235.69 µs | 1,704.19 µs |

The same 128×32 JVP schedule beat the shipped rCM kernel in all 22 paired trials at both query lengths. Median paired speedups were **1.48× and 1.46×**. Removing the two dead products by hand closed most of the gap. Against that control the generated kernel was 1.029× and 1.017× faster. The generated primal and tangent each had relative L2 error below 0.31% on these Wan inputs.

We screened 11 tile shapes on a separate seed at 1,560 queries, timed the primal and its JVP separately and froze the tile choices before the two reported input seeds and the longer sequence. The fastest measured primal used 128×64, with 128×32 within 0.4%. Their generated derivatives differed substantially. Using the JVP's choice improved the two reported query lengths by 1.54× and 1.26× over the primal's choice. At a common 64×32 tile, marking the text inputs constant reduced the 1,560-query JVP from 158.12 to 116.80 µs. The numerical results and timings apply to the returned attention and its JVP alone. [Tile screen](tiles.csv) · [Paired samples](results)

![Lines of maintained kernel or adapter code and microseconds for a Wan cross-attention JVP](code-comparison.png)

| Other BF16 inputs | Generated | Compiled dense JVP | Strong fused control |
|---|---:|---:|---:|
| All Q/K/V directions, B1 H12 S512 | 80.06 µs | 253.71 µs | 84.03 µs, shipped rCM |
| TritonBench no-op, all Q/K/V | 43.31 µs | 133.40 µs | 26.70 µs, shipped rCM |
| TritonBench relative position, all Q/K/V | 44.02 µs | 133.48 µs | 28.74 µs, rCM with the same score |
| TritonBench no-op, value only | 22.78 µs | 94.29 µs | 22.76 µs, two Flash SDPA calls. 16.46 µs, hand-fused value specialization |

The relative-position score lowered and differentiated without a new derivative rule. Its JVP errors against FP64 were 0.169–0.170% for generated and 0.716–0.721% for handwritten rCM with the bias. The separate nonlinear probe `3*tanh(score/3)` stopped at the TTIR `tt.extern_elementwise` call to `__nv_tanhf`. Reproduce that compiler diagnostic with `python benchmark.py --cases softcap --rcm /tmp/rcm --output /tmp/flex-softcap`. [Diagnostic](softcap-error.txt)

Ordinary `autograd.grad` on the compiled public FlexAttention operation returned all three gradients, each within 0.030% relative L2 of FP64 on the FP16 smoke test. Native `torch.func.jvp` failed on this PyTorch revision for eager, compile-of-JVP, and JVP-of-compiled forward. The probe exercised each with and without reverse-mode `requires_grad`. The generated JVP benchmark uses its separate kernel adapter. [Dispatch probe](native.json) · [Native backward implementation](https://github.com/pytorch/pytorch/blob/0d62256a2b23365f8e1604297eb23a6545102aa8/torch/_higher_order_ops/flex_attention.py#L747-L829)

## Check the measurements

The Wan inputs use 12 heads of width 128 and 512 text tokens. Query lengths 1,560 and 6,240 model one and four 30×52 latent patch grids at 480p. They preserve the model's BSHD input strides. The 512-token self-attention control differentiates all three inputs. The Meta cases use the exact default B=8, H=16, S=128, D=128 contiguous uniform shape with the no-op and relative-position score and their dense masks. The value-only case on the same shape has an additional direct control. Its two outputs are simply `SDPA(Q,K,V)` and `SDPA(Q,K,dV)`. [Wan 1.3B configuration](https://github.com/NVlabs/rcm/blob/ed3cb14dd936f92cdc9f9381af7369991509b41f/rcm/configs/defaults/net.py#L23-L34) · [Video resolutions](https://github.com/NVlabs/rcm/blob/ed3cb14dd936f92cdc9f9381af7369991509b41f/rcm/datasets/utils.py#L26-L31) · [TritonBench CLI defaults](https://github.com/meta-pytorch/tritonbench/blob/345c230523dcc17d41a0e6e6b4663bbd44fdf1a4/tritonbench/operators/flex_attention/operator.py#L103-L122) · [Input generator](https://github.com/meta-pytorch/tritonbench/blob/345c230523dcc17d41a0e6e6b4663bbd44fdf1a4/tritonbench/operators/flex_attention/operator.py#L189-L296) · [Score modifiers](https://github.com/meta-pytorch/tritonbench/blob/345c230523dcc17d41a0e6e6b4663bbd44fdf1a4/tritonbench/operators/flex_attention/operator.py#L935-L960)

The dense framework control compiles `torch.func.jvp` on matmul, FP32 softmax and matmul. Each rCM variant retains the upstream search over all 48 configurations and writes its original log-sum-exp output. The custom relative-position control adds the same bias inside the rCM kernel. The value-only hand specialization directly returns `P dV` alongside `P V`. The generated kernel inherits its auxiliary outputs from Inductor. The fixed 64×32 tile is used for the all-active rows. For the larger query-only inputs we also run the same fixed template with explicit zero `dK` and `dV`. The all-active 128×64 derivative exceeded the RTX 5090 shared-memory limit at the 1,560-query input.

Each method must pass a 0.015 FP64 relative L2 check on each complete output and tangent. Benchmarks use random tensors, two seeds and 11 rounds per seed. Each round shuffles the methods and measures 12 CUDA graph replays with CUDA events. Compilation, allocations, zero construction, weight projections and the rest of training are outside the measured region. All model inputs are synthetic. [Raw timings and errors](results) · [Numerical oracle and timing](benchmark.py)

## Reproduce

The run used NVIDIA RTX 5090, PyTorch `0d62256a2b`, the `fwddiff` frontend in `myfork/enzyme` and the Enzyme-JAX extension with SHA-256 `72451477afb2a5f4cda29409d3e17fa9eb667d62c401fb640f23e9d3cbc2e852`. Build details for this extension appear in the [attention VJP study](../attention/results/attention-sm120/README.md). Run from this directory.

```sh
git clone https://github.com/NVlabs/rcm.git /tmp/rcm
git -C /tmp/rcm checkout ed3cb14dd936f92cdc9f9381af7369991509b41f
python probe.py
python tune.py /tmp/flex-tiles.csv
TRITON_CACHE_AUTOTUNING=1 python benchmark.py --rcm /tmp/rcm --output /tmp/flex-results
python summarize.py /tmp/flex-results --plot /tmp/flex-jvp.png
python code_comparison.py --rcm /tmp/rcm --results /tmp/flex-results --plot /tmp/flex-code.png
```
