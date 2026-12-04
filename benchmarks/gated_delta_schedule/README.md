# Should a Gated DeltaNet JVP reuse the forward tile?

FLA's recurrent kernel assigns one program a slice of the value channels and all 128 key channels. Differentiating it adds a second recurrent state for the tangent. This benchmark varies the number of value channels per program and the number of warps. It measures the forward, its TTIR-generated directional derivative and a hand-differentiated recurrence on exactly the same candidate schedules. [Original benchmark and pinned FLA source](../gated_delta_jvp/)

For each sequence length, selection uses seed 42 and seven shuffled timing rounds for each of 15 tile/warp combinations. Evaluation uses seed 123 and 21 shuffled rounds, retaining the winning configurations for each method and FLA's original 8-channel, one-warp choice. Each sample times eight CUDA graph replays. Every tested configuration passes an output check. Both derivative implementations must also pass an FP64 JVP check with relative L2 error below 2 × 10⁻⁶. The input has one batch element, 16 heads, width 128 and one direction through all five inputs.

## Held-out GPU times

| Tokens | Forward choice (channels, warps) | JVP choice | AD on forward choice | AD on JVP choice | AD on FLA default | Best hand-selected JVP |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 16 | 2, 1 | 4, 1 | 12.29 µs | 10.50 µs | 10.50 µs | 10.50 µs |
| 64 | 4, 1 | 4, 1 | 32.77 µs | 32.77 µs | 36.86 µs | 34.82 µs |
| 2048 | 4, 1 | 2, 1 | 1705.60 µs | 1568.00 µs | 1995.26 µs | 1610.50 µs |

At 2048 tokens, selecting the tile for the derivative saved **8.1%** against using the forward's winner and **21.4%** against FLA's default tile. The generated JVP also beat the independently tuned handwritten recurrence in all 21 held-out rounds by a paired median of 2.7% in throughput. The [chunked handwritten algorithm](../gated_delta_jvp/) remains faster for this long input. At 64 tokens, both forward and JVP selected the same tile. At 16 tokens several primal medians tied at the timer's resolution and the choice followed the lexicographic tie-breaker. [All selection and evaluation samples](results/)

![Gated DeltaNet time by method and schedule at 2048 tokens](results/t2048.png)

## Reproduce

Use the environment from the [operator benchmark](../gated_delta_jvp/README.md). Run from this folder.

```sh
for t in 16 64 2048; do
    python sweep.py --length "$t" --output "results/t$t.csv"
done
python summarize.py results/t16.csv results/t64.csv results/t2048.csv
python summarize.py results/t2048.csv --plot results/t2048.png
```
