# Fine-tuning the released HDRNet

`fit.py` restores the authors’ Local Laplacian checkpoint, predicts its bilateral grid and guide, transforms an RGB photograph, measures RGB mean-squared error against a target, and updates all 482,080 learned parameters with Adam. The generated reverse kernel computes the two gradients that connect the high-resolution image loss to the learned grid and guide. The source photograph stays fixed in all three implementations. [Released model](https://github.com/google/hdrnet/blob/e9a5bf59a232ee7562d02a6cf4dc5cef6191b6c6/hdrnet/models.py#L40-L195) · [Authors’ training objective and optimizer](https://github.com/google/hdrnet/blob/e9a5bf59a232ee7562d02a6cf4dc5cef6191b6c6/hdrnet/bin/train.py#L88-L123)

We fit each pair independently. The 400 × 600 pair is image 2 in the LOL training split, a real low-light photograph with a corresponding normal exposure. The 1,024 × 1,024 pair comes from HDRNet's identity training example, which uses the same image as input and target. Restoring the Local Laplacian weights gives that task a nonzero initial loss. These are eight-update, single-photo adaptation jobs. [LOL dataset](https://daooshee.github.io/BMVC2018website/) · [HDRNet identity example](https://github.com/google/hdrnet/tree/e9a5bf59a232ee7562d02a6cf4dc5cef6191b6c6/sample_data/identity)

`model.py` ports the release's low-resolution convolutional and fully connected branches, affine-grid predictor, and full-resolution 16-knot guide curves. The checkpoint has 29 learned tensors and no batch-normalization state. Each run checks its grid and guide against the original TensorFlow graph on the same image. It then checks the RGB prediction, all 29 parameter gradients and their first Adam update against independent eager PyTorch. We compare the final parameter change and the entire loss trajectory to the compiled control. The three methods start from identical weights with fresh Adam moments.

The timer includes the predictor, bilateral filter, MSE, autograd, gradient initialization, fused FP32 Adam and Python dispatch. It starts after copying the initial weights and clearing the optimizer state and ends after synchronizing the last update. The first update creates Adam’s moments inside the timed interval. Input decoding, host-to-device transfers, compilation, warmup and a post-update loss evaluation take place outside it. We interleave the three methods in a shuffled order on one RTX 5090. The PyTorch control compiles the coefficient CNN, native grid sampler and loss as one graph. The handwritten CUDA and Triton paths each compile the same coefficient CNN and MSE and call their own bilateral autograd operator. The full-resolution learned guide uses eager PyTorch on all three paths. Compiling this guide together with the CNN in our PyTorch build produced incorrect gradients for the color matrix and its bias on the LOL pair. The eager control caught the discrepancy.

## Eight updates from the checkpoint

| Photo and target | Compiled PyTorch | Handwritten CUDA | Triton + TTIR AD | MSE before → after |
| --- | ---: | ---: | ---: | ---: |
| LOL low → normal exposure, 400 × 600 | 20.62 ms | **19.40 ms** | 23.17 ms | 0.108074 → 0.068163 |
| HDRNet identity example, 1,024 × 1,024 | 83.56 ms | 55.59 ms | **54.55 ms** | 0.018003 → 0.010083 |

These are median wall times over seven separate fits. The generated operator takes 75 source lines, including autograd and the activity choice for the source image. The scheduled CUDA operator and its bindings take 165 lines, including both RGB-gradient specializations, and the native PyTorch operator takes 20. The rest of HDRNet and the optimizer are shared. TTIR AD saves 29.01 ms against the compiled control and 1.04 ms against tuned CUDA on the larger photo. On the smaller real exposure pair it takes 2.55 ms longer than the compiled control and 3.77 ms longer than tuned CUDA. [LOL trial timings](results/lol/timings.csv) · [Identity trial timings](results/identity/timings.csv)

The generated first-step concatenated parameter gradient differed from eager PyTorch by relative L2 errors of 1.38 × 10⁻⁷ on LOL and 9.72 × 10⁻⁸ on the identity example. After the eighth update, differences from the compiled control's entire parameter change were 1.65 × 10⁻⁶ and 1.53 × 10⁻⁶, respectively. The largest relative difference in MSE across the two generated training trajectories was 3.01 × 10⁻⁷. [LOL gradients and updates](results/lol/checks.csv) · [Identity gradients and updates](results/identity/checks.csv)

## Reproduce the two fits

Run these commands from `benchmark/bilateral`. Fetch the published model, photograph and TensorFlow environment as described in the checkpoint instructions. The CUDA environment needs PyTorch, Pillow, the reverse-enabled Triton frontend at `03bead828c`, its matching Enzyme-JAX binding and nvcc. The recorded builds use CUDA 12.9, `TORCH_CUDA_ARCH_LIST=12.0` and `TORCHINDUCTOR_COMPILE_THREADS=1`. [Checkpoint download](../pretrained/README.md) · [Bilateral operators and CUDA schedule](../README.md)

```sh
curl -fL https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/resolve/bdef22d0f5803da8775114496a6689333265e157/lol_dataset.zip -o /tmp/lol.zip
sha256sum /tmp/lol.zip
unzip -oq /tmp/lol.zip 'lol_dataset/our485/*/2.png' -d /tmp/lol
ckpt=/tmp/hdrnet-checkpoint/pretrained_models/local_laplacian/normal_1024
TF_ENABLE_ONEDNN_OPTS=0 /tmp/hdrnet-tf/bin/python -m training.export "$ckpt" /tmp/lol/lol_dataset/our485/low/2.png /tmp/lol.npz
TF_ENABLE_ONEDNN_OPTS=0 /tmp/hdrnet-tf/bin/python -m training.export "$ckpt" /tmp/hdrnet-input.png /tmp/identity.npz --size 1024 1024
export TORCH_CUDA_ARCH_LIST=12.0 TORCHINDUCTOR_COMPILE_THREADS=1
python -m training.fit /tmp/lol.npz /tmp/lol/lol_dataset/our485/high/2.png /tmp/lol-fit
python -m training.fit /tmp/identity.npz /tmp/hdrnet-input.png /tmp/identity-fit
```

The pinned LOL archive’s SHA-256 is `419fddc48958cd0f5599939ee0248852a37ceb8bb738c9b9525e95b25a89de9a`. `training.export` verifies the three checkpoint files before reading their weights. `environment.json` records hashes of both input photographs, the runtime and predictor errors. `checks.csv` gives individual parameter errors. `loss.csv` contains every training loss and `timings.csv` records each full-job wall time.

## One epoch on all of LoL

We also trained the released HDRNet model on every one of LoL's 485 low/normal-light training pairs at the original 400 × 600 resolution. Each update uses a different photograph and updates all 482,080 parameters. After the last update we evaluate the 15 untouched test pairs. The published training and test image identifiers are disjoint. [LoL dataset and paper](https://daooshee.github.io/BMVC2018website/)

Across seven paired runs, the median time from the first host-to-device transfer through the held-out scores was **1.202 s compiled PyTorch, 1.117 s TTIR AD and 0.941 s tuned CUDA**. TTIR AD finished ahead of PyTorch in six of seven rounds. CUDA finished ahead of AD in all seven. Each method reached 17.80–18.38 dB mean per-image test PSNR over three training orders, up from 7.83 dB pretrained. The largest within-round difference between methods was 0.0019 dB. Scores use RGB in [0,1], unclipped model predictions, and per-image MSE.

Each round restores the common checkpoint and starts a fresh Adam optimizer with learning rate 0.0001. The timed job includes normalization and transfers from pinned host memory, the complete learned predictor and guide, the bilateral transform, loss, backward, 485 optimizer updates, and final evaluation. PNG decoding and low-resolution input preparation took 4.98 s once before the runs. Compilation and that common input preparation are outside the paired timings. As in the single-photo comparison, the learned guide runs in native PyTorch for all methods.

After preparing the checkpoint and LoL archive above, run this from `benchmark/bilateral` in the same environment as `training.fit`.

```sh
python -m training.lol_epoch /tmp/lol.npz /tmp/lol_dataset.zip /tmp/lol-epoch.csv
```

[All paired times, mean squared errors and PSNRs](results/lol-epoch.csv)

## Mini-batch training at the original resolution

At batch sizes 4 and 8, the model with the generated bilateral backward completed an epoch ahead of both compiled PyTorch and the tuned handwritten CUDA in all seven paired rounds. All 485 training pairs and 15 test pairs are 400 × 600. We retained the last batch of one or five photographs, respectively. The three methods start from the same Local Laplacian checkpoint, train in the same image order and update all 482,080 weights.

![Bilateral operator source lines and median full-epoch time, with a dot for each of seven runs](results/lol-batches/comparison.png)

| Batch | Adam updates | Compiled PyTorch | Tuned CUDA | Triton + TTIR AD | Mean test PSNR over three orders |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (earlier run) | 485 | 1.202 s | **0.941 s** | 1.117 s | 17.80–18.38 dB |
| 4 | 122 | 1.074 s | 0.876 s | **0.831 s** | 17.98–18.04 dB |
| 8 | 61 | 1.119 s | 0.936 s | **0.879 s** | 17.33–17.42 dB |

The bars show median wall time on one RTX 5090. Using the ratio within each paired round, TTIR AD took 5.1% and 5.4% less time than CUDA at batches 4 and 8, and 22.7% and 21.5% less than compiled PyTorch. The 20, 165 and 75 source lines count the respective bilateral operator and its bindings. The predictor, learned guide, optimizer and data pipeline are shared. [Individual rounds, run order and scores](results/lol-batches/epochs.csv) · [Operator implementations](../README.md)

The timer includes packing shuffled decoded photos into pinned host buffers, transfers and normalization, training, Adam and per-image evaluation on the 15 untouched targets. Each round packs once and charges that same measured time to every method and both batch sizes (median 22 ms). The earlier singleton run directly transferred one pinned photograph at a time. We exclude disk reads, PNG decoding, the common 256 × 256 predictor input preparation, compilation and restoring the checkpoint. Batch-size order alternates across rounds, method order is shuffled, and the training order cycles through seeds 17, 43 and 97.

PyTorch compiles the coefficient CNN, native grid sampler and loss together. The custom operators run between the compiled CNN and loss. All paths run the learned guide in eager PyTorch. We kept the earlier CUDA schedule of 16 cooperating lanes per pixel and 64 threads per block. Triton processes 32 pixels per program, with a second grid dimension for the batch.

The unprocessed low-light test images score 7.773328 dB and the pretrained network scores 7.831739 dB. The largest within-round difference in final test PSNR across implementations was 0.0000026 dB. We checked RGB, loss, all 29 parameter gradients and the first Adam change against eager PyTorch on a full batch and a tail at each batch size. The generated concatenated first gradient agreed within 1.0 × 10⁻⁷ relative L2. Across the 42 complete runs, the largest relative L2 difference in final parameter change against the compiled control was 1.63 × 10⁻⁴, and the worst relative difference in training MSE at any update was 3.0 × 10⁻⁶. [Per-parameter gradient and first-update checks](results/lol-batches/first-step.csv)

From `benchmark/bilateral`, use the checkpoint, LoL archive and software versions above. The recorded run used four host threads. The figure requires Matplotlib and cloc 2.10.

```sh
OMP_NUM_THREADS=4 python -m training.lol_batches /tmp/lol.npz /tmp/lol.zip /tmp/lol-batches --rounds 7
python -m training.plot_lol_batches --results /tmp/lol-batches/epochs.csv --output /tmp/lol-batches/comparison.png
```
