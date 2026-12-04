# MovieLens 100K tensor factorization

Fit user, movie and week factors to the official `u1.base` split and report RMSE on `u1.test`. The same optimizer and batches run with generated Triton gradients, handwritten Triton or compiled PyTorch. `sparse_cp.py` can also measure the effect of repeated row indices independently of training. Use CUDA PyTorch and the Triton AD frontend with its matching Enzyme-JAX extension.

From this directory:

```sh
curl -fLsS https://files.grouplens.org/datasets/movielens/ml-100k.zip -o /tmp/ml-100k.zip
python time_movielens_fit.py /tmp/ml-100k.zip --output /tmp/movielens-fit.csv
python sparse_cp_movielens.py /tmp/ml-100k.zip --csv /tmp/movielens-rmse.csv
python plot.py /tmp/movielens-rmse.csv /tmp/movielens.png
python sparse_cp.py --output /tmp/cp-sweep
python plot_sweep.py /tmp/cp-sweep/timings.csv /tmp/sparse-cp.png
```

The loader checks the archive hash. The fit checks generated gradients against FP64 PyTorch before applying AdamW. [GroupLens terms](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) · [Dataset citation](https://doi.org/10.1145/2827872) · [Original measurements, figures and ablations](https://github.com/vimarsh6739/triton/tree/d3bff09221c5e31b155bbc14c6b0cd827baaa7e0/benchmarks/movielens)
