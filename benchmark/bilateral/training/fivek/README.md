# Learning a photographer’s edits with HDRNet

Fine-tune the released Local Laplacian HDRNet on eight original MIT–Adobe FiveK camera photographs and their Expert C retouches. Score the resulting model on the next three eligible scenes. The same 11 pairs are rendered at 1.04 and 4.15 megapixels. The full-resolution photo is fixed, while each step differentiates through the bilateral grid and guide and updates every learned weight. Each trial starts from the same 482,080 parameters and fresh Adam moments. [FiveK photographs and expert renditions](https://data.csail.mit.edu/graphics/fivek/) · [HDRNet model and training checks](../README.md)

![Bilateral operator source and complete eight-photo fitting times at two resolutions](results/fit.png)

| Complete job | Compiled PyTorch | Handwritten CUDA | Triton + TTIR AD |
| --- | ---: | ---: | ---: |
| 1.04 MP | 322.19 ms | 230.51 ms | **225.20 ms** |
| 4.15 MP | 1,416.82 ms | 1,076.27 ms | **1,063.52 ms** |

Each bar is a median over seven complete runs. The marks show individual wall times. The source count covers the bilateral operator, bindings and autograd wrapper, excluding the shared model and harness. Compared with the compiled control, the complete generated job is 1.43× faster at 1.04 MP and 1.33× at 4.15 MP. It finishes within 2.4% of tuned CUDA at both sizes. [1.04 MP trials](results/832/timings.csv) · [4.15 MP trials](results/1664/timings.csv)

At 1.04 MP, mean held-out PSNR rises from 17.25 dB at the initial checkpoint to 18.29–18.54 dB across the three training orders. At 4.15 MP it rises from 17.22 to 18.26–18.48 dB. The unmodified camera render itself scores 22.79 and 22.68 dB, respectively. All three implementations track one another to within 0.000015 dB on every test image. These eight-example fits improve on the starting filter while the unmodified rendering achieves the highest PSNR. [Raw input quality](results/input_quality.csv) · [1.04 MP per-scene PSNR](results/832/quality.csv) · [4.15 MP per-scene PSNR](results/1664/quality.csv)

The 512-update follow-up includes an independent repeat of the same compiled PyTorch program. [Longer fit and parameter sensitivity](results/convergence/README.md)

## Photographs

`prepare.py` develops each DNG with LibRaw's AHD demosaicing, camera white balance, sRGB output and fixed gamma `(2.4, 12.92)`, with automatic brightness disabled. It reads the sensor's active area, default crop and orientation from the DNG metadata. It converts the original 16-bit Expert C TIFF to 8-bit sRGB using its embedded ROMM/ProPhoto profile and Little CMS's relative-colorimetric intent. The input is our specified camera rendering. The target is the published human retouch. [Original files and SHA-256](sources.csv)

The train IDs are 1–8. The test IDs are 10–12. We skipped ID 9 because its diagonal sensor has a nonunit default pixel scale. All 11 camera crops match their target’s native dimensions. As an independent alignment check, cross-correlating intensity gradients at 384-pixel thumbnail scale peaks at zero displacement for all 11 pairs. To preserve portrait and landscape orientations, we center-crop both members to 3:2 or 2:3 and box-downsample the same field of view to 1,248 × 832 and 2,496 × 1,664, or the portrait equivalents. The smallest original has 6.02 megapixels. [Per-scene geometry](results/geometry.csv)

The test Expert C pairs are withheld from all 32 adaptation updates. HDRNet's Local Laplacian pretraining used FiveK source photographs with filter-generated targets, so the checkpoint could have seen these source scenes under different supervision. This small retouching experiment measures implementation parity and training throughput using one local split. [HDRNet paper, section 4.1.1](https://groups.csail.mit.edu/graphics/hdrnet/data/hdrnet.pdf#page=8)

## Measure and reproduce

Every trial trains four epochs in the same order for all three methods, with batch size one and fused FP32 Adam at 0.0001. Timers include pinned-host RGB transfers and scaling, both learned predictors, the bilateral application, image MSE, backward, all weight updates and the three held-out evaluations. Separate timestamps cover training alone and training plus evaluation. Model loading, file decoding, compilation, warmup and reset occur before timing. Each resolution runs in a fresh process. We rotate through three image-order seeds and shuffle the implementations across seven trials on one RTX 5090.

The compiled PyTorch path combines the coefficient CNN, native grid sampler and MSE. CUDA and TTIR compile the same coefficient CNN and MSE and call their bilateral operators. All three execute the same native PyTorch full-resolution guide. The parent benchmark documents the incorrect color-matrix gradient seen when compiling that guide in this PyTorch build. The first-step check compares every method against native eager PyTorch on the first photograph. The full-fit check compares parameter changes and per-image PSNR between methods. [Model, controls and compiler versions](../README.md)

Run from `benchmark/bilateral`. The rendering environment used Python 3.12, RawPy 0.25.1 with LibRaw 0.21.4, tifffile 2025.10.16, Pillow 13.0.0, NumPy 2.5.5 and `tificc` from Little CMS 2.14. The script fetches the pinned originals from MIT and verifies their hashes. Use the parent checkpoint instructions to create the NPZ with the released network weights. Its photograph is used only by the checkpoint exporter.

```sh
python3.12 -m venv /tmp/fivek-render
/tmp/fivek-render/bin/pip install rawpy==0.25.1 tifffile==2025.10.16 pillow==13.0.0 numpy==2.5.5
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /tmp/fivek-render/bin/python -m training.fivek.prepare /tmp/fivek-originals /tmp/fivek-pairs
export TORCH_CUDA_ARCH_LIST=12.0 TORCHINDUCTOR_COMPILE_THREADS=1
python -m training.fivek.fit /tmp/lol.npz /tmp/fivek-pairs /tmp/fivek-fit/832 --short-edge 832
python -m training.fivek.fit /tmp/lol.npz /tmp/fivek-pairs /tmp/fivek-fit/1664 --short-edge 1664
python -m training.fivek.plot --results /tmp/fivek-fit --output /tmp/fivek-fit/fit.png
```
