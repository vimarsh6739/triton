# A fixed 512-update FiveK fit

We extended the 1.04 MP run to 64 epochs over the same eight Expert C retouches. We set the budget before running it, used the unchanged release checkpoint and Adam, and scored the same three photographs after the last update. An independent second compiled PyTorch job starts from identical weights and follows the same order as the other three jobs. [Photographs, source lines and the 32-update control](../../README.md)

| Implementation | Median complete job | Mean held-out PSNR by seed, 17 / 43 / 97 | Largest per-image PSNR difference from compiled |
| --- | ---: | --- | ---: |
| PyTorch compiled | 5.093 s | 18.4313 / 18.4232 / 18.4507 dB | reference |
| PyTorch compiled repeat | 5.051 s | 18.4317 / 18.4273 / 18.4507 dB | 0.00874 dB |
| Handwritten CUDA | 3.604 s | 18.4321 / 18.4271 / 18.4520 dB | 0.00760 dB |
| Triton + TTIR AD | 3.543 s | 18.4313 / 18.4231 / 18.4496 dB | 0.00288 dB |

Each time covers all 512 complete updates, host transfers and three evaluations. The median uses three complete runs. The generated implementation starts at 17.25 dB and ends between 18.42 and 18.45 dB. Training MSE drops from about 0.030 on the first epoch to 0.00105 on the last. The unchanged sRGB camera inputs average 22.79 dB on the held-out photographs. Longer optimization improves the training fit but does not surpass the camera rendering on this split. [Training times and losses](timings.csv) · [Per-image quality](quality.csv) · [Camera input quality](../input_quality.csv)

The 32-update study required relative L2 differences of at most 1% in the final *parameter change* and at most 0.05 dB per test image. We kept both thresholds. After 512 updates, five of the nine comparisons to compiled PyTorch exceed the parameter threshold. This includes the compiled repeat at 1.31% and 1.50% on seeds 43 and 97. TTIR exceeds it on seed 97 at 1.48%. The maximum is 2.30% for handwritten CUDA on seed 97. Every per-image quality comparison passes. On the first update all four methods' concatenated parameter gradients agree with native eager PyTorch to relative L2 below 10⁻⁷. [All fitted parameter and PSNR checks](fit_checks.csv) · [First-step gradients](first_step.csv)

An initial run stopped on seed 43 at a 2.41% TTIR parameter-change difference. The completed run below writes each raw outcome before returning a failing status for the original threshold violations. That preserves both the results and the failed check. Run from `benchmark/bilateral` with the prepared photos and checkpoint.

```sh
python -m training.fivek.fit /tmp/lol.npz /tmp/fivek-pairs /tmp/fivek-long --short-edge 832 --epochs 64 --rounds 3 --repeat-reference
```
