# Train HDRNet with a Triton bilateral filter

The released HDRNet predicts an affine color grid and a guide from the input photograph. The generated reverse kernel sends the image loss back to both predictors. Start with [the slice and its backward](triton_ad.py) or [train on every paired LoL exposure](training/README.md). The complete fit shares its model, data, MSE and optimizer between native PyTorch, tuned CUDA and Triton AD.

To measure just the operator, use the authors' sample photograph and either their trained activations or a guide made from image luminance. The runner checks the RGB output and all three input gradients against FP64 before timing. Run from this directory in a CUDA PyTorch environment with nvcc, Pillow, the reverse-enabled Triton frontend and its matching Enzyme-JAX extension.

```sh
curl -fL https://raw.githubusercontent.com/google/hdrnet/e9a5bf59a232ee7562d02a6cf4dc5cef6191b6c6/sample_data/input.png -o /tmp/hdrnet-input.png
python bench.py /tmp/hdrnet-input.png /tmp/hdrnet-run
```

[Original checkpoint and activation extraction](pretrained/README.md) · [Optional published CUDA baseline](cuda/README.md) · [Expert C retouching workload](training/fivek/README.md) · [Original measurements and figures](https://github.com/vimarsh6739/triton/tree/d3bff09221c5e31b155bbc14c6b0cd827baaa7e0/benchmarks/hdrnet)
