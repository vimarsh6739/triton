# Learning the rotary frequencies in a vision transformer

RoPE-ViT learns two spatial frequencies for each rotary pair, attention head and layer. A patch at image coordinates `(x,y)` rotates a pair of channels by `x*fx + y*fy`. Training learns both frequencies from the gradients of the query and the key. The released ImageNet DeiT-S uses 12 blocks, six heads and 64 channels per head. Its parameter has shape `[2,12,192]`. The model rotates every image token and leaves the class token untouched. [Released classifier](https://github.com/naver-ai/rope-vit/blob/48d8df50250056a837672609bf764d80fb545869/models/vit_rope.py#L79-L103) · [Trainable frequencies](https://github.com/naver-ai/rope-vit/blob/48d8df50250056a837672609bf764d80fb545869/models/vit_rope.py#L140-L156) · [Pretrained model](https://huggingface.co/naver-ai/rope_mixed_deit_small_patch16_LS/tree/861edba1a542891456302b8f87afd4f289aa4abe)

FlashAttention's Triton rotary operator implements the adjoint of the rotation for the input. Its autograd function returns `None` for both cosine and sine tables. Liger's forward and backward explicitly handle its Llama-style pairing and similarly provide only input gradients. The vision model uses interleaved pairs and head-specific learned frequencies. Its existing implementation uses native PyTorch complex multiplication and autograd. [FlashAttention autograd function](https://github.com/Dao-AILab/flash-attention/blob/ab8db38950873b3e17e72676f034fff0293edd9f/flash_attn/layers/rotary.py#L38-L90) · [FlashAttention Triton kernel](https://github.com/Dao-AILab/flash-attention/blob/ab8db38950873b3e17e72676f034fff0293edd9f/flash_attn/ops/triton/rotary.py) · [Liger backward](https://github.com/linkedin/Liger-Kernel/blob/cc29eda82744aece335c1ca4bd3ace5c9d768048/src/liger_kernel/ops/rope.py#L302-L313)

The Triton forward in `kernels.py::rotate` accepts the even and odd channels, both frequency arrays, and both coordinates. The benchmark lowers that function to TTIR and applies Enzyme reverse mode. The generated tile produces four gradients, including reductions across image coordinates for both frequency arrays. A handwritten outer kernel chooses query/key, assigns each tile its output addresses, and writes frequency partials. A final PyTorch reduction combines them across batches, the two projections and tiles. The manually differentiated control uses the same tile, precision, buffers and final reduction. This integration differentiates the value function within an explicit memory schedule.

`benchmark.py` times one attention block's patch rotations, both rotated outputs, both input gradients and the full frequency gradient. Inputs use the strides of a packed QKV projection including the class token. The controls are the release-style complex PyTorch formulation, an equivalent real-valued implementation compiled with Inductor, and the handwritten Triton tile. Every tensor is checked against FP64. CUDA graph times exclude compilation and allocation setup. No weights, attention matmul or optimizer are in the operator timer.

`model_step.py` loads all 176 learnable tensors and both coordinate buffers from the authors' released checkpoint and replays its 12 evaluation-mode blocks using PyTorch operations. Cross-entropy supervises the standard PyTorch Hub Samoyed photograph, ImageNet class 258. The complex reference builds its phase tables across layers in one operation as in the release. The real-valued compiled control compiles only the replacement operator; all methods share the same native PyTorch attention, MLP and SGD. Each paired step starts from restored weights, includes the forward, backward and SGD update, and ends at device synchronization. The photo is decoded and the checkpoint restored outside the timer.

## Measured on an RTX 5090

| Workload | PyTorch complex | Inductor, real arithmetic | Handwritten Triton | TTIR reverse |
|---|---:|---:|---:|---:|
| 224², one image, FP32, forward + VJP | 45.31 µs | 8.53 µs | 8.28 µs | 8.28 µs |
| 224², eight images, BF16, forward + VJP | 65.79 µs | 14.51 µs | 14.34 µs | 14.34 µs |
| 384², eight images, BF16, forward + VJP | 100.69 µs | 26.79 µs | 20.82 µs | 20.91 µs |
| Pretrained 12-block classifier, 224², one FP32 SGD step | 14.19 ms | 15.72 ms | 13.62 ms | 13.73 ms |

Each operator entry is a median across 15 randomized paired rounds. At 384² the generated tile finished ahead of Inductor in 15/15, and the paired hand/AD ratio had median 1.000. Across the three cases the generated frequency gradient agreed with FP64 to relative L2 within 2.41 × 10⁻⁷. The maximum relative error among BF16 outputs and activation gradients was 0.00166. Liger’s release returned gradients for Q and K and `None` for cosine and sine when all four inputs required gradients in a separate standard-layout probe.

In nine paired whole-model SGD steps, the generated tile finished ahead of native complex PyTorch in eight rounds. The wall-time difference is 0.46 ms by the medians. The handwritten tile completed seven rounds ahead of the generated tile. All methods classified the Samoyed correctly with cross-entropy 0.41851. All 176 parameter gradients from the generated model matched the native complex control within 2.91 × 10⁻⁵ relative L2, including 4.81 × 10⁻⁶ for the trained frequency tensor. This experiment uses one image, synthetic operator inputs at other shapes, and one GPU. [Operator times and order](results/timings.csv) · [FP64 checks](results/checks.csv) · [Full-model times](results/model-steps.csv) · [Every model gradient](results/model-checks.csv)

![Paired mixed rotary and full model results](results/timings.png)

## What happens when Inductor can compile the whole model?

The real-valued PyTorch model completes the full SGD step in **9.25 ms**. The compiled model with the generated Triton derivative takes **10.70 ms**. Real PyTorch finished first in **15 of 15** randomized paired rounds. The 384² BF16 operator result and the 224² FP32 model step measure different shapes, precision and surrounding code.

Both compiled paths use `torch.compile(fullgraph=True, dynamic=False)` over all twelve blocks, the classifier and cross-entropy. AOTAutograd captures the model backward. Both paths time the same eager foreach SGD update. `registered.py` exposes the Triton forward and its generated VJP as opaque PyTorch custom operators. Inductor can fuse adjacent operations in the real-valued path. Attributing the time difference to fusion, materialization or dispatch would require a kernel-level profile. The released complex formulation ran eagerly. With the pinned compiler, trying to compile it raised `KeyError: 'complex64'` during Inductor’s Triton type-signature generation.

| 224² image, FP32 | Median full SGD step |
|---|---:|
| Released complex PyTorch, eager | 14.77 ms |
| Eager model with Triton AD | 13.93 ms |
| Whole-model Inductor, real PyTorch rotation | 9.25 ms |
| Whole-model Inductor, generated Triton rotation VJP | 10.70 ms |

Each step predicted ImageNet class 258 with loss 0.41851. Against the released eager computation, all 176 parameter gradients from compiled Triton AD agreed within 2.08 × 10⁻⁵ relative L2. The learned frequency gradient differed by 4.66 × 10⁻⁶. [Timing order and samples](results/whole-graph/model-steps.csv) · [All gradients](results/whole-graph/model-checks.csv)

![Whole-model timing samples, with median marked by a dark line](results/whole-graph/timings.png)

## Reproduce

The run used Triton 3.9.0 with the reverse-enabled frontend at `d3004dd29a`, Enzyme-JAX’s TTIR rules, PyTorch `2.12.0a0+git0d62256` and Pillow. The model check needs NumPy. Run from this directory.

```sh
python benchmark.py --output /tmp/mixed-rope-results
curl -fL https://huggingface.co/naver-ai/rope_mixed_deit_small_patch16_LS/resolve/861edba1a542891456302b8f87afd4f289aa4abe/pytorch_model.bin -o /tmp/ropevit.bin
curl -fL https://raw.githubusercontent.com/pytorch/hub/c3beaae7d32fca2a23fec30aa7938ef5c9b6e5d5/images/dog.jpg -o /tmp/ropevit-dog.jpg
python model_step.py /tmp/ropevit.bin /tmp/ropevit-dog.jpg --output /tmp/mixed-rope-results --rounds 9
python model_step.py /tmp/ropevit.bin /tmp/ropevit-dog.jpg --output /tmp/mixed-rope-whole --whole-graph --rounds 15
python plot.py  # regenerate the figures from the checked-in CSVs
```

The checkpoint SHA-256 is `2e7a0511c552acb279458ba172356b739787358cf4f34769eaef12193cc52e02` and the example image SHA-256 is `f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a`.

Add `--compile-complex` to the whole-graph command to reproduce the complex compiler failure.
