# Reverse-mode Triton on GradBench LogSumExp

GradBench asks AD tools to express stable LogSumExp with a max, an exponential, a sum and a log. It checks both the value and every input's derivative against its C++ implementation. This adapter runs the original GradBench evaluator with the Triton reverse-mode API. [Benchmark specification](https://github.com/gradbench/gradbench/blob/cae45ece6c40f861cf0fa15828673fd5e92ecd28/evals/lse/README.md) · [Official evaluator](https://github.com/gradbench/gradbench/blob/cae45ece6c40f861cf0fa15828673fd5e92ecd28/python/gradbench/gradbench/evals/lse/run.py)

Start with `tile_lse` in [tool.py](tool.py). Each program reduces 256 elements. Applying the same reduction to successive block outputs recovers the global LogSumExp. The adapter saves the block outputs, seeds the final scalar with one and walks the levels in reverse using `autodiff(tile_lse)`. Only the validation code contains the softmax gradient formula.

The official runner accepted all **20/20** FP64 evaluations on one RTX 5090. The ten vectors have 2,500 to 1,280,000 elements sampled uniformly from [0, 1). A separate Python check compares against a shifted exponential and a compensated sum. Across 2,557,500 gradient entries, the largest per-entry relative error was **7.56 × 10⁻¹⁴**. The largest absolute primal error was 1.78 × 10⁻¹⁵ and the largest error in total gradient mass was 2.22 × 10⁻¹⁶. Five additional cases passed, including tied maxima spanning tiles and finite inputs with magnitude 1,000. [All ten sizes and timings](results.csv) · [Stress cases](stress.py)

At 1,280,000 inputs, the median primal took 68.8 µs and the complete gradient call took 446.5 µs. These are warmed, synchronized host timings with three repeats. They include Python dispatch, temporary tensor allocation and all reduction levels. GPU input creation, device-to-host output conversion and the JSON protocol are outside the timer. This run supplies a correctness baseline for one GradBench task.

## Reproduce

Use a CUDA PyTorch environment with the Triton AD frontend and a matching Enzyme-JAX extension. This run used Triton frontend `03bead828c`, PyTorch 2.12.0a0+git0d62256 and CUDA 12.9. GradBench also needs a C++ compiler, Rust with Cargo and its Python dependencies (`numpy`, `pydantic>=2`, and `dataclasses-json`).

```sh
# From this Triton worktree
tool_dir="$(pwd)/benchmarks/gradbench_lse"
git clone https://github.com/gradbench/gradbench /tmp/gradbench-lse
cd /tmp/gradbench-lse
git checkout cae45ece6c40f861cf0fa15828673fd5e92ecd28
make -C cpp
make -C tools/manual bin/lse
cargo build --release --locked -p gradbench
export PYTHONPATH="$(pwd)/python/gradbench:${PYTHONPATH:-}"
./target/release/gradbench run \
    --eval 'python python/gradbench/gradbench/evals/lse/run.py --min-runs 3 --min-seconds 0' \
    --tool "python '$tool_dir/tool.py'" --output /tmp/lse.jsonl
python "$tool_dir/summarize.py" /tmp/lse.jsonl
python "$tool_dir/stress.py"
```
