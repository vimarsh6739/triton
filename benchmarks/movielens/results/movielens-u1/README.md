# Training with the generated sparse CP pullback

## Does the whole fit finish sooner?

| Eight training epochs and evaluation | Median time, RTX 5090 |
| --- | ---: |
| Compiled PyTorch loss gradient | 11.729 ms |
| Triton loss with generated reverse | 11.762 ms |
| Handwritten Triton reverse | 11.775 ms |

This is effectively a tie. These are medians of 36 complete fits per method, using three initializations and 12 shuffled rounds for each. Every fit shuffles 80,000 ratings each epoch, performs 320 minibatch gradient and fused AdamW updates in total, and evaluates both training and held-out RMSE. All three variants use CUDA graphs for the full and tail minibatch shapes. The timed region starts with the tables initialized and the data on the GPU. Loading, compilation and graph capture happen once before measurement.

The fitted models had test RMSE of 1.0572, 1.0502 and 1.0450 on the 20,000 held-out ratings, using the same permutation for each method at each seed. Within each round the largest difference in test RMSE was below 6e-9. The harness checks the AD gradient against FP64 and compares the first optimizer update for all three tables. The framework control uses Inductor to compile the gradient of the scalar minibatch loss. Every implementation uses the same fused AdamW.

```sh
python benchmarks/movielens/time_movielens_fit.py /tmp/ml-100k.zip --rounds 12 --output full-fit.csv
```

The experiment used PyTorch 2.12.0a0+git0d62256 and the reverse-enabled Triton 3.9 frontend at d3004dd29a, with CUDA 12.9 ptxas. [Paired timings and RMSE](full-fit.csv) · [GroupLens dataset](https://grouplens.org/datasets/movielens/100k/) · [Sparse CP objective](https://www.sandia.gov/app/uploads/sites/143/2021/10/daniel-dunlavy-2011-AcDuKoMo11.pdf)

## Training curves

A rank-16 user × item × week model trained on the 80,000 ratings in MovieLens 100K's official `u1.base` split. At each minibatch the existing `sampled_loss` Triton kernel produces the squared residual losses and all three factor gradients via `autodiff(sampled_loss)`. PyTorch AdamW updates the parameters with those gradients.

On the 20,000 ratings in `u1.test`, final RMSE was **1.0541, 1.0680 and 1.0503** across three initializations. Predicting the training mean of 3.52835 for every example gives **1.1537**. Training RMSE started at 1.119 and ended between 0.641 and 0.645. Before each run, the generated losses and gradients passed an elementwise check against FP64 eager PyTorch on 1,023 training ratings. The largest relative L2 gradient error across the factors and seeds was below 1.71e-7.

![Training curves and final held-out RMSE](movielens.png)

The split and eight-epoch budget were fixed before running. Each seed saw the test loss once, at the end. We subtracted the training mean and binned Unix timestamps into seven-day intervals. A time factor initialized near one lets the weeks share a user-item model at the start. All factors were trained with an AdamW learning rate and weight decay of 0.01, minibatches of 2,048, and one warp per Triton program. For 32 test records with a factor absent from training, prediction falls back to the training mean. Results cover one split and a mean-rating baseline. The held-out entries span the same collection period as training.

## Reproduce

Use the one-warp Enzyme/Triton build and GPU configuration in the [sparse CP benchmark](../sparse-cp-sm120/config.json). The archive stays outside the checkout. The script verifies its SHA-256 before reading the two splits.

```sh
curl -fLsS https://files.grouplens.org/datasets/movielens/ml-100k.zip -o /tmp/ml-100k.zip
export TRITON_PTXAS_PATH=/path/to/cuda-12.9/bin/ptxas
python benchmarks/movielens/sparse_cp_movielens.py /tmp/ml-100k.zip --csv /tmp/movielens.csv
python benchmarks/movielens/results/movielens-u1/plot.py /tmp/movielens.csv /tmp/movielens.png
```

Repeated rows accumulate floating-point gradients in GPU scheduling order. The recorded training curves can vary slightly even with the same random seed. [Recorded metrics](metrics.csv)

MovieLens 100K was collected by GroupLens at the University of Minnesota. Cite F. Maxwell Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context* (2015). GroupLens provides the research-use and redistribution terms in its dataset README. [Dataset terms](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) · [Citation](https://doi.org/10.1145/2827872)
