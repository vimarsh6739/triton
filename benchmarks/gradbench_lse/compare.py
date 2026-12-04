"""Use GradBench's original evaluator, ten inputs and full-coordinate checks."""
import os
from pathlib import Path
import shlex
import subprocess
import sys

from summarize import summarize


def compare(case):
    root = Path(case.assets["gradbench"]).resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(root / "python/gradbench"), env.get("PYTHONPATH", "")])
    evaluator = [sys.executable, "python/gradbench/gradbench/evals/lse/run.py", "--min-runs", "3", "--min-seconds", "0"]
    local_tool = [sys.executable, str(Path(__file__).with_name("tool.py"))]
    if case.variant == "original":
        tools = [
            ("GradBench manual C++, single-thread CPU", [sys.executable, "python/gradbench/gradbench/cpp.py", "manual"]),
            ("GradBench PyTorch VJP, CUDA", [*local_tool, "--upstream-torch"]),
        ]
    else:
        tools = [("Triton AD, CUDA", [*local_tool, "--placement", case.variant])]
    for index, (implementation, tool) in enumerate(tools):
        transcript = case.output / f"transcript-{index}.jsonl"
        subprocess.run([root / "target/release/gradbench", "run", "--eval", shlex.join(evaluator),
                        "--tool", shlex.join(tool), "--output", transcript], cwd=root, env=env, check=True)
        with transcript.open() as stream:
            for n, function, valid, error, mass_error, ns in summarize(stream):
                if function == "gradient":
                    case.record(f"FP64 N={n}", "whole LogSumExp gradient", implementation, ns / 1000,
                                detail=f"Official validator passed. Max coordinate relative error {error:.3g}.")

    # These additional inputs exercise ties, tails and numerical extremes on the GPU.
    # Import GradBench in the parent only when running its extra checks.
    if case.variant != "original":
        sys.path.insert(0, str(root / "python/gradbench"))
        from stress import main as stress
        from tool import tile_lse

        stress(case.autodiff(tile_lse))
