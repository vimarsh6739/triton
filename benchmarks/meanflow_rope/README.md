# Forward-mode AD for Improved Mean Flows

Improved Mean Flows trains a one-step generative model by differentiating its velocity prediction along a latent and time direction. The training code asks for the velocity `u` and the directional derivative `du` in one `jax.jvp` call. It compares `u + (t − r) du` to the velocity target in its training loss, stopping the gradient through `du` before taking parameter gradients. Each attention block normalizes its queries and keys with learned RMS scales and applies a fixed rotary position embedding (RoPE). A fused Triton forward for this operation can supply both its value and JVP through `fwddiff`. [Released training objective](https://github.com/Lyy-iiis/imeanflow/blob/bf60cd7cb653f6628e59d48034b333c5eba445e2/imf.py#L364-L384) · [JAX model caller](https://github.com/Lyy-iiis/imeanflow/blob/bf60cd7cb653f6628e59d48034b333c5eba445e2/models/imfDiT.py#L45-L63) · [Released PyTorch model caller](https://github.com/Lyy-iiis/imeanflow/blob/04687983e821b3ad01f54f03dc44194a33c20c54/models/imfDiT.py#L53-L72)

## A rotation can silently drop the tangent

The authors’ separate PyTorch release is for inference. Adapting it to a JVP exposes a difference between the frameworks’ dtype views. A quarter-turn sends `[1, 2, 3, 4]` to `[-2, 1, -4, 3]`. Its Jacobian applies the same quarter-turn, so the tangent `[5, 6, 7, 8]` must become `[-6, 5, -8, 7]`. The authors’ PyTorch `.view(torch.complex64)` and `.view(x.dtype)` give the correct primal and silently produce an all-zero tangent. Their JAX expression gives the expected tangent on JAX 0.11.0. PyTorch's differentiable `view_as_complex` and `view_as_real` also pass, as does differentiating the equivalent real arithmetic in a Triton kernel. [Four-scalar reproducer](quarter_turn.py) · [PyTorch source](https://github.com/Lyy-iiis/imeanflow/blob/04687983e821b3ad01f54f03dc44194a33c20c54/models/imfDiT.py#L407-L413) · [JAX source](https://github.com/Lyy-iiis/imeanflow/blob/bf60cd7cb653f6628e59d48034b333c5eba445e2/models/imfDiT.py#L379-L385)

This difference propagates through the released 88,948,256-parameter iMF-B/2 checkpoint. Three seeded latent directions gave identical primal predictions with the original and corrected PyTorch implementations. The original's complete velocity JVP had **73–79% relative L2 error** versus the corrected result. Substituting it into `u + (t − r) du` changed that tensor by **39–45%**. TTIR AD at all 24 query/key sites lowered the maximum complete-model JVP error to **7.3 × 10⁻⁶**. Centered finite differences of the complete predictor at step 0.0005 independently agreed with the corrected JVP within 0.005 relative L2 in every case. [Checkpoint](https://huggingface.co/Lyy0725/iMF/blob/fbc11eb6687c5b6cff9beec1e6bb28fd2be46adb/iMF-B-2.pth) · [Per-seed predictions, tangents and finite-difference checks](results/model.csv)

## RTX 5090 measurements

| FP32 primal + JVP, median | Corrected compiled PyTorch | Generated Triton | Handwritten Triton |
| --- | ---: | ---: | ---: |
| One Q or K tensor, 1 image | 4.900 µs | 2.252 µs | 1.992 µs |
| One Q or K tensor, 8 images | 13.360 µs | 7.452 µs | 6.400 µs |
| One Q or K tensor, 32 images | 89.224 µs | 52.944 µs | 52.380 µs |
| Complete compiled iMF-B/2 velocity and JVP, 1 image | **14.640 ms** | 14.920 ms | — |

The generated kernel takes one primal and one incoming activation tangent. The learned scale stays constant for this data-direction JVP. All three implementations return both normalized, rotated values and directional derivatives. The operator benchmark matches the released iMF-B/2 configuration. Each 4 × 32 × 32 latent yields 256 patches and the model adds 20 conditioning tokens. The Q and K tensors each have 276 tokens, 12 heads and 64 channels per head. The compiled PyTorch control applies `torch.func.jvp` to a differentiable real-valued implementation. Each result passed an FP64 reference. The generated and handwritten Triton controls share the same tile and launch settings. The handwritten control implements the RMS directional derivative directly. Kernel times use eight calls per CUDA graph with external events, interleaved across 31 rounds per batch. [iMF-B/2 dimensions](https://github.com/Lyy-iiis/imeanflow/blob/04687983e821b3ad01f54f03dc44194a33c20c54/models/imfDiT.py#L421-L428) · [Token layout](https://github.com/Lyy-iiis/imeanflow/blob/04687983e821b3ad01f54f03dc44194a33c20c54/models/imfDiT.py#L249-L262) · [Kernel and controls](kernels.py) · [Kernel measurements](results/kernel.csv)

On the complete model with eager dispatch, corrected PyTorch took 43.36 ms, TTIR AD 32.75 ms and handwritten Triton 30.17 ms. Compiling each complete model with `fullgraph=True` changed the result. The all-PyTorch model was faster in **33/33** paired rounds, by 1.8% at the median paired ratio. The generated kernel’s local speedup did not produce a full compiled-model speedup. The compiled comparison exposes the generated primal and JVP as a single PyTorch custom op so the surrounding model compiles in both cases. [Whole-graph implementation](compiled_model.py) · [Raw wall times](results/compiled-model.csv)

![Kernel and complete-model JVP timing](results/timing.png)

Each model measurement runs a warmed FP32 velocity prediction and its input/time JVP through the released weights, with TensorFloat32 disabled. It uses a batch of one seeded synthetic latent, class 207, `t=0.6`, `r=0.25`, a unit tangent for `h = t − r` and a seeded Gaussian latent tangent. The released network uses `h` for time conditioning, so varying `h` gives the time derivative with `r` fixed. The training recipe uses its predicted conditional velocity as the latent tangent and also trains an auxiliary head. This benchmark evaluates the released velocity predictor, which includes four shared blocks and eight velocity blocks. A parameter backward, optimizer update, real training batch and sample FID are outside this measurement.

## Reproduce

Use CUDA PyTorch, Triton with `triton.experimental.fwddiff`, and its matching Enzyme-JAX extension. This run used PyTorch 2.12.0a0+git0d62256, CUDA 12.9, the 3.9.0 Triton frontend at `03bead828c`, and Enzyme-AD 0.0.10 extension SHA-256 `72451477afb2a5f4cda29409d3e17fa9eb667d62c401fb640f23e9d3cbc2e852`.

```sh
git clone --branch torch https://github.com/Lyy-iiis/imeanflow /tmp/imeanflow-torch
git -C /tmp/imeanflow-torch checkout 04687983e821b3ad01f54f03dc44194a33c20c54
curl -fL https://huggingface.co/Lyy0725/iMF/resolve/fbc11eb6687c5b6cff9beec1e6bb28fd2be46adb/iMF-B-2.pth -o /tmp/iMF-B-2.pth
echo '5923f151471ad7d6dbc41bd06ffd8fb9b65e438b0d078a594ff6a3de6971b5b2  /tmp/iMF-B-2.pth' | sha256sum -c -
cd benchmarks/meanflow_rope
python quarter_turn.py
python benchmark.py /tmp/meanflow-jvp
python model.py /tmp/imeanflow-torch /tmp/iMF-B-2.pth /tmp/meanflow-jvp --rounds 7
python compiled_model.py /tmp/imeanflow-torch /tmp/iMF-B-2.pth /tmp/meanflow-jvp --rounds 11
python plot.py /tmp/meanflow-jvp /tmp/meanflow-jvp/timing.png
```
