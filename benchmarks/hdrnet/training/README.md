# Fine-tune the released HDRNet on paired photographs

Use the original TensorFlow checkpoint to initialize the PyTorch HDRNet. The benchmark checks the grid and guide against the released network, then checks predictions, all 29 parameter gradients and the first Adam update against eager PyTorch. The same training loop runs compiled PyTorch, a tuned handwritten CUDA filter and generated Triton gradients. Input photos stay fixed.

Fetch the [checkpoint and original image](../pretrained/README.md). Run from `benchmarks/hdrnet`. The export command uses the TensorFlow environment. The training commands use CUDA PyTorch, nvcc, Pillow, and the Triton AD frontend with the matching Enzyme-JAX extension. The plotting command uses Matplotlib and cloc.

```sh
curl -fL https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/resolve/bdef22d0f5803da8775114496a6689333265e157/lol_dataset.zip -o /tmp/lol.zip
unzip -oq /tmp/lol.zip 'lol_dataset/our485/*/2.png' -d /tmp/lol
ckpt=/tmp/hdrnet-checkpoint/pretrained_models/local_laplacian/normal_1024
TF_ENABLE_ONEDNN_OPTS=0 /tmp/hdrnet-tf/bin/python -m training.export "$ckpt" /tmp/lol/lol_dataset/our485/low/2.png /tmp/lol.npz
OMP_NUM_THREADS=4 python -m training.lol_batches /tmp/lol.npz /tmp/lol.zip /tmp/lol-fit --batch-sizes 4 8
python -m training.plot_lol_batches --results /tmp/lol-fit/epochs.csv --output /tmp/lol-fit/epochs.png
```

The epoch uses all 485 LoL training pairs and scores all 15 test pairs. Pass `--batch-sizes 1` for single-photo updates. For a small fit on just one pair run `python -m training.fit /tmp/lol.npz /tmp/lol/lol_dataset/our485/high/2.png /tmp/single-photo`. To reproduce the identity task, export the authors' sample image at `--size 1024 1024` and use the same image as the target. [Original training objective](https://github.com/google/hdrnet/blob/e9a5bf59a232ee7562d02a6cf4dc5cef6191b6c6/hdrnet/bin/train.py#L88-L123) · [Measurements and limitations](https://github.com/vimarsh6739/triton/tree/d3bff09221c5e31b155bbc14c6b0cd827baaa7e0/benchmarks/hdrnet/training)
