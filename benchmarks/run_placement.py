"""Run each benchmark's upstream implementation and TTIR pass placements on matching inputs."""
import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

from test_utils import PLACEMENTS, Pipeline


ROOT = Path(__file__).resolve().parent
VARIANTS = ("original", *PLACEMENTS)


class Case:
    def __init__(self, folder, variant, output, assets):
        self.folder = folder
        self.variant = variant
        self.output = output
        self.assets = {**assets.get("shared", {}), **assets.get(folder, {})}
        self.pipeline = None if variant == "original" else Pipeline(variant)

    def autodiff(self, kernel, **opts):
        return self.pipeline.autodiff(kernel, **opts)

    def fwddiff(self, kernel, **opts):
        return self.pipeline.fwddiff(kernel, **opts)

    def record(self, workload, scope, implementation, us, *, check="pass", detail=""):
        if us is not None and (not math.isfinite(float(us)) or us <= 0):
            raise ValueError(f"Invalid duration {us} in {workload}/{scope}")
        if us is None and check == "pass":
            raise ValueError(f"Passed timing record without a duration in {workload}/{scope}")
        record = dict(folder=self.folder, variant=self.variant, workload=workload, scope=scope,
                      implementation=implementation, us=us, check=check, detail=detail)
        with (self.output / "measurements.jsonl").open("a") as stream:
            print(json.dumps(record, allow_nan=False), file=stream)

    @staticmethod
    def time(fn, prepare=None, *, rounds=21):
        """Warmed CUDA-event latency including eager dispatch gaps. Exclude buffer resets."""
        import torch

        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = []
        for trial in range(rounds + 4):
            if prepare is not None:
                prepare()
            start.record()
            result = fn()
            end.record()
            end.synchronize()
            if trial >= 4:
                samples.append(start.elapsed_time(end) * 1000)
            del result
        return statistics.median(samples)


def worker(case):
    folder = ROOT / case.folder
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("workload_comparison", folder / "compare.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.compare(case)
    if not (case.output / "measurements.jsonl").is_file():
        raise RuntimeError(f"{case.folder}/{case.variant} returned without reporting any comparisons")


def summarize(output):
    rows = []
    for path in sorted(output.glob("*/*/measurements.jsonl")):
        rows.extend(json.loads(line) for line in path.read_text().splitlines())
    if not rows:
        raise ValueError(f"No measurements in {output}")
    with (output / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    cases = {}
    for r in rows:
        row = cases.setdefault((r["folder"], r["workload"], r["scope"]), {})
        value = f'{r["us"]:.3f}' if r["us"] is not None else "—"
        if r["check"] != "pass":
            value += f' ({r["check"]})'
        row.setdefault(r["variant"], []).append(f'{r["implementation"]} {value}')
    with (output / "table.md").open("w") as stream:
        print("All durations are in microseconds. Each cell names the measured implementation.", file=stream)
        print("\n| Folder | Workload | Timed operation | Original | None | Pre | Post | Both |", file=stream)
        print("|---|---|---|---|---|---|---|---|", file=stream)
        for key, row in sorted(cases.items()):
            cells = [*key, *["<br>".join(row.get(v, ["—"])) for v in VARIANTS]]
            print("| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |", file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", help="benchmark folder names (default: all)")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--assets", type=Path, help="JSON mapping folder names to asset maps; use shared for common assets")
    parser.add_argument("--variants", choices=VARIANTS, nargs="+", default=VARIANTS)
    parser.add_argument("--summarize", action="store_true", help="regenerate the table from this local run")
    parser.add_argument("--worker", choices=VARIANTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.summarize:
        summarize(output)
        return
    folders = sorted(p.parent.name for p in ROOT.glob("*/compare.py"))
    current = Path.cwd().resolve()
    selected = args.folders or ([current.name] if current.parent == ROOT and current.name in folders else folders)
    if set(selected) - set(folders):
        parser.error(f"Unknown benchmark folder. Available folders: {', '.join(folders)}")
    assets = args.assets.resolve() if args.assets else None
    configuration = json.loads(assets.read_text()) if assets else {}
    if args.worker:
        [folder] = selected
        case = Case(folder, args.worker, output, configuration)
        worker(case)
        return
    output.mkdir(parents=True, exist_ok=False)
    revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    (output / "run.json").write_text(json.dumps(dict(revision=revision, folders=selected, variants=args.variants,
                                                     start_unix=time.time()), indent=2))
    failure = False
    for folder in selected:
        variants = list(args.variants)
        random.Random(f"{folder}:17").shuffle(variants)
        for variant in variants:
            dest = output / folder / variant
            dest.mkdir(parents=True)
            cmd = [sys.executable, str(Path(__file__).resolve()), folder, "--worker", variant, "--output", str(dest)]
            if assets:
                cmd.extend(["--assets", str(assets)])
            print(folder, variant, flush=True)
            with (dest / "run.log").open("w") as log:
                env = {**os.environ, **configuration.get("environment", {}).get(folder, {})}
                proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode:
                failure = True
                case = Case(folder, variant, dest, {})
                case.record("entry point", "process", variant, None, check="failed", detail=f"exit {proc.returncode}; see run.log")
    summarize(output)
    if failure:
        sys.exit(1)


if __name__ == "__main__":
    main()
