# GradBench LogSumExp

[tool.py](tool.py) gives GradBench the primal and a Triton-generated gradient of its FP64 LogSumExp workload. Every 256 elements reduce to one value. The reverse traverses those same reduction levels with `autodiff(tile_lse)`. GradBench supplies the input grid, C++ reference, timing loop and JSON-lines validator. The optional transcript check validates every gradient coordinate and the stress test covers ties and extreme inputs. [Upstream evaluation](https://github.com/gradbench/gradbench/tree/cae45ece6c40f861cf0fa15828673fd5e92ecd28/evals/lse)

Use CUDA PyTorch, Triton AD and its matching Enzyme-JAX extension, plus the pinned GradBench checkout with its Python dependencies, Cargo and a C++ compiler.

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

[Archived run, timings and original report](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/gradbench_lse).
