# MovieLens tensor factorization

Train a rank-16 user × item × week model on the official MovieLens 100K `u1` split. The complete fit compares gradients from TTIR AD, handwritten Triton and compiled PyTorch using the same AdamW optimizer. The separate sparse CP sweep measures how repeated indices affect accumulation into shared factor rows.

- [Complete training, test RMSE, timings and reproduction](results/movielens-u1/README.md)
- [Sparse CP gradient and contention measurements](results/sparse-cp-sm120/README.md)
