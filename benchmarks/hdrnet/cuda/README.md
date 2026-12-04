# HDRNet's original CUDA operator

Extract the four slice-and-apply kernels directly from the published TensorFlow source. The PyTorch binding launches them on the caller's current CUDA stream. The default extraction resolves the guide-gradient convention at an exact depth-bin boundary. Use `--as-published` to reproduce Google's original comparison at those boundaries.

Run from `benchmarks/hdrnet`:

```sh
curl -fL https://raw.githubusercontent.com/google/hdrnet/e2f1833e0afe9781eaed942d4c9bb6db496f4bc0/hdrnet/ops/bilateral_slice.cu.cc -o /tmp/hdrnet-slice.cu.cc
export HDRNET_CUDA_INCLUDE=/tmp/hdrnet-include
python cuda/prepare.py /tmp/hdrnet-slice.cu.cc "$HDRNET_CUDA_INCLUDE"
python bench.py /tmp/hdrnet-input.png /tmp/hdrnet-reference --methods cuda ttir
```
