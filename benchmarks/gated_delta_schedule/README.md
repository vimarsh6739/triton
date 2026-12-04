# Choose a tile for the gated delta JVP

Run the same [FLA recurrence](../gated_delta_jvp/README.md) for its primal, TTIR JVP and handwritten JVP. Choose a value-channel tile and warp count on one seed. Compare the choices to the released schedule on another seed after FP64 validation.

Use the FLA environment from the operator benchmark. Run from this directory.

```sh
for t in 16 64 2048; do
    python sweep.py --length "$t" --output "results/t$t.csv"
done
python summarize.py results/t16.csv results/t64.csv results/t2048.csv
python summarize.py results/t2048.csv --plot results/t2048.png
```

[Archived run, timings and original report](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/gated_delta_schedule).
