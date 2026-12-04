# MIT–Adobe FiveK retouching with HDRNet

Fit the released HDRNet with the same generated filter, compiled PyTorch and CUDA controls as the [LoL benchmark](../README.md). Eight camera photographs and their Expert C retouches are training pairs and three further pairs measure held-out PSNR. The manifest pins each DNG/TIFF and its hash. [FiveK source photographs](https://data.csail.mit.edu/graphics/fivek/) · [Source manifest](sources.csv)

Run from `benchmarks/hdrnet`. The rendering environment used Python 3.12, RawPy 0.25.1 with LibRaw 0.21.4, tifffile 2025.10.16, Pillow 13.0.0, NumPy 2.5.5 and `tificc` from Little CMS 2.14. The script fetches the pinned originals from MIT and verifies their hashes. Use the parent checkpoint instructions to create the NPZ with the released network weights. Its photograph is used only by the checkpoint exporter.

```sh
python3.12 -m venv /tmp/fivek-render
/tmp/fivek-render/bin/pip install rawpy==0.25.1 tifffile==2025.10.16 pillow==13.0.0 numpy==2.5.5
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /tmp/fivek-render/bin/python -m training.fivek.prepare /tmp/fivek-originals /tmp/fivek-pairs
export TORCH_CUDA_ARCH_LIST=12.0 TORCHINDUCTOR_COMPILE_THREADS=1
python -m training.fivek.fit /tmp/lol.npz /tmp/fivek-pairs /tmp/fivek-fit/832 --short-edge 832
python -m training.fivek.fit /tmp/lol.npz /tmp/fivek-pairs /tmp/fivek-fit/1664 --short-edge 1664
python -m training.fivek.plot --results /tmp/fivek-fit --output /tmp/fivek-fit/fit.png
```

[Archived measurements and convergence study](https://github.com/vimarsh6739/triton/tree/d3bff09221c5e31b155bbc14c6b0cd827baaa7e0/benchmarks/hdrnet/training/fivek)
