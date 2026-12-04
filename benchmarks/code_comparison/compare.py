"""Time the actual programs counted by the source-comparison figure."""
import csv
from functools import partial
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from code_comparison.adamw import bench as adamw, generated as adam_generated, handwritten as adam_hand
from code_comparison.groupnorm import benchmark as groupnorm
from code_comparison.movielens import bench as movie, generated as movie_generated, handwritten as movie_hand


def compare(case):
    original = case.variant == "original"
    name = "handwritten" if original else "generated"
    adam = adam_hand if original else SimpleNamespace(
        primal=adam_generated.primal,
        jvp=partial(adam_generated.jvp, kernel=case.fwddiff(adam_generated.step)),
        vjp=partial(adam_generated.vjp, kernel=case.autodiff(adam_generated.step)),
    )
    samples, checks = [], []
    for seed in (17, 67):
        times, errors = adamw.run(4_194_307, seed, 41, {name: adam})
        samples.extend(times)
        checks.extend(errors)
    adamw.write_rows(case.output / "adamw-timings.csv", samples)
    adamw.write_rows(case.output / "adamw-checks.csv", checks)
    for mode in ("jvp", "vjp"):
        case.record(f"Figure AdamW {mode.upper()}", "4,194,307 elements, single kernel", name,
                    median(r["us"] for r in samples if r["mode"] == mode))

    gn_fn = (groupnorm.manual.groupnorm if original else
             partial(groupnorm.generated.groupnorm, reverse=case.autodiff(groupnorm.generated.forward_kernel)))
    implementations = {name: gn_fn}
    if original:
        implementations["Liger"] = groupnorm.liger
    with (case.output / "groupnorm-timings.csv").open("w") as times, (case.output / "groupnorm-checks.csv").open("w") as accuracy:
        t, a = csv.writer(times), csv.writer(accuracy)
        t.writerow(("seed", "batch", "channels", "spatial", "channels_per_group", "dtype", "method", "trial", "us"))
        a.writerow(("seed", "batch", "channels", "spatial", "channels_per_group", "dtype", "method", "phase",
                    "field", "relative_l2", "max_abs"))
        for shape, k, dtype in [((3, 30, 47), 3, torch.float32), ((3, 30, 47), 3, torch.bfloat16),
                                ((2, 4096, 512), 4, torch.bfloat16), ((8, 4096, 512), 4, torch.bfloat16)]:
            for seed in (51, 137):
                groupnorm.run(shape, k, dtype, seed, 51, t, a, implementations)
    with (case.output / "groupnorm-timings.csv").open() as f:
        rows = list(csv.DictReader(f))
    for shape in sorted({(r["batch"], r["channels"], r["spatial"], r["dtype"]) for r in rows}):
        for provider in implementations:
            values = [float(r["us"]) for r in rows if r["method"] == provider
                      and (r["batch"], r["channels"], r["spatial"], r["dtype"]) == shape]
            case.record("Figure GroupNorm " + "×".join(shape[:3]) + " " + shape[3], "forward + backward", provider, median(values))

    data, _, _ = movie.load_ratings(Path(case.assets["movielens_100k"]), center_dtype=torch.float64)
    fn = (movie_hand.differentiate if original else
          partial(movie_generated.differentiate, reverse=case.autodiff(movie_generated.squared_loss)))
    samples = {scope: [] for scope in ("kernel", "batch")}
    for seed in (17, 43):
        torch.manual_seed(seed)
        factors = [torch.randn(int(col.max()) + 1, 16, device="cuda") * .05 for col in data[0]]
        factors[2].add_(1)
        batches = torch.randperm(len(data[1]), device="cuda").split(2048)
        for scope, times in samples.items():
            args = SimpleNamespace(scope=scope, calls=32, rounds=51)
            for ids in (batches[0], batches[-1]):
                rows, checks = movie.measure(data, factors, ids, seed, args, {name: fn})
                tag = f"movielens-{scope}-{len(ids)}-{seed}"
                movie.save_csv(case.output / (tag + "-checks.csv"), checks)
                times.extend(rows)
    for scope, times in samples.items():
        movie.save_csv(case.output / f"movielens-{scope}-timings.csv", times)
        for size in sorted({r["batch"] for r in times}):
            values = [r["us"] for r in times if r["batch"] == size]
            case.record(f"Figure MovieLens {size} ratings", scope, name, median(values))
