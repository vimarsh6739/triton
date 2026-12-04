"""Fine-tune HDRNet on eight FiveK retouches and score three held-out photographs."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import triton
from PIL import Image
from triton.experimental.autodiff import _enzyme_version

from training.fit import Job, check_step, difference, write_csv


def read_pairs(directory, short_edge):
    def host(image):
        return torch.from_numpy(np.array(image)).unsqueeze(0).pin_memory()

    splits = {"train": [], "test": []}
    with Path(__file__).with_name("sources.csv").open() as manifest:
        for row in csv.DictReader(manifest):
            name, split = row["name"], row["split"]
            folder = directory / str(short_edge) / split
            with Image.open(folder / f"{name}_input.png") as image, Image.open(folder / f"{name}_expert_c.png") as target:
                if image.size != target.size or min(image.size) != short_edge:
                    raise ValueError(f"Unexpected shape for {name}")
                low = image.resize((256, 256), Image.Resampling.NEAREST)
                splits[split].append((name, (host(low), host(image), host(target))))
    return splits["train"], splits["test"]


def device_inputs(pair):
    return tuple(t.cuda(non_blocking=True).float().div_(255) for t in pair)


@torch.no_grad()
def evaluate(job, pairs):
    losses = [job.objective(*device_inputs(pair))[1] for _, pair in pairs]
    return torch.stack(losses).double().cpu().numpy()


def main(argv=None, methods=("compiled", "cuda", "ttir"), **job_options):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="training.export checkpoint NPZ")
    parser.add_argument("images", type=Path, help="paired images from training.fivek.prepare")
    parser.add_argument("output", type=Path)
    parser.add_argument("--short-edge", type=int, choices=(832, 1664), required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--repeat-reference", action="store_true", help="repeat compiled PyTorch from identical weights")
    args = parser.parse_args(argv)
    if min(args.epochs, args.rounds) < 1:
        parser.error("epochs and rounds must be positive")
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    train, test = read_pairs(args.images, args.short_edge)
    with np.load(args.checkpoint) as checkpoint:
        jobs = {name: Job(name, checkpoint, 1e-4, **job_options) for name in methods}
        if args.repeat_reference:
            jobs["compiled_repeat"] = Job("compiled", checkpoint, 1e-4)
        oracle = Job("eager", checkpoint, 1e-4)
    first = device_inputs(train[0][1])
    reference = oracle.observe(first)
    checks, before = [], {}
    for name, job in jobs.items():
        print(f"Checking {name} gradients", flush=True)
        checks.extend(check_step(name, job, first, reference))
        # Compile a training step in both orientations and warm the evaluation specializations.
        for portrait in (False, True):
            example = next(pair for _, pair in train if (pair[1].shape[1] > pair[1].shape[2]) == portrait)
            job.step(device_inputs(example))
        job.reset()
        before[name] = evaluate(job, test)
    del first, reference, oracle
    write_csv(args.output / "first_step.csv", ("method", "field", "relative_l2", "max_abs"), checks)

    order_rng = random.Random(71)
    methods = list(jobs)
    timings, scores, fit_checks, failed_checks = [], [], [], []
    for trial in range(args.rounds):
        seed = (17, 43, 97)[trial % 3]
        rng = random.Random(seed)
        order = [i for _ in range(args.epochs) for i in rng.sample(range(len(train)), len(train))]
        order_rng.shuffle(methods)
        updates, heldout = {}, {}
        for name in methods:
            job = jobs[name]
            job.reset()
            torch.cuda.synchronize()
            start = time.perf_counter()
            train_losses = [job.step(device_inputs(train[i][1]))[1] for i in order]
            torch.cuda.synchronize()
            trained = time.perf_counter()
            heldout[name] = evaluate(job, test)
            finished = time.perf_counter()
            updates[name] = job.total_update().cpu()
            observed = torch.stack(train_losses).cpu().numpy()
            first_epoch, last_epoch = observed[:len(train)].mean(), observed[-len(train):].mean()
            if not np.isfinite(observed).all() or not np.isfinite(heldout[name]).all():
                raise ValueError(f"{name} produced nonfinite errors")
            timings.append((trial, seed, name, len(order), len(test), trained - start, finished - start,
                            float(first_epoch), float(last_epoch)))
            for (image, _), initial, final in zip(test, before[name], heldout[name]):
                scores.append((trial, seed, name, image, initial, final, -10 * np.log10(initial), -10 * np.log10(final)))
            print(f"{trial} {name}: {finished-start:.3f} s, mean PSNR {(-10*np.log10(heldout[name])).mean():.4f} dB",
                  flush=True)
        for name in jobs:
            relative, absolute = difference(updates[name], updates["compiled"])
            db = np.abs(10 * np.log10(heldout[name] / heldout["compiled"])).max()
            within_tolerance = db <= 0.05 and relative <= 0.01
            fit_checks.append((trial, seed, name, relative, absolute, db, within_tolerance))
            if not within_tolerance:
                failed_checks.append((seed, name, relative, db))

    write_csv(args.output / "timings.csv", ("trial", "seed", "method", "updates", "test_images", "training_seconds",
              "training_and_eval_seconds", "first_epoch_mse", "last_epoch_mse"), timings)
    write_csv(args.output / "quality.csv", ("trial", "seed", "method", "image", "initial_mse", "final_mse",
              "initial_psnr_db", "final_psnr_db"), scores)
    write_csv(args.output / "fit_checks.csv", ("trial", "seed", "method", "update_relative_l2", "update_max_abs",
              "max_test_psnr_difference_db", "within_tolerance"), fit_checks)
    metadata = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                "triton": triton.__version__, "enzyme": _enzyme_version(),
                "short_edge": args.short_edge, "epochs": args.epochs, "rounds": args.rounds, "lr": 1e-4,
                "initial_head": "checkpoint", "repeat_reference": args.repeat_reference}
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if failed_checks:
        raise ValueError(f"Recorded checks outside 1% parameter-change or 0.05 dB per-image tolerance: {failed_checks}")


if __name__ == "__main__":
    main()
