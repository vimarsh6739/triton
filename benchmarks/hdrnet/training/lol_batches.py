"""Train one ordinary minibatch epoch on all 485 LoL pairs and score all 15 held-out images."""

import argparse
import csv
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from training.fit import Job, check_step, difference, write_csv
from training.lol_epoch import check_archive, evaluate, load_split, to_cuda


METHODS = ("compiled", "cuda", "ttir")
BATCH_SIZES = (4, 8)


def collate(train, storage, seed):
    """Pack one shuffled epoch into reusable pinned buffers for all methods."""
    indices = list(range(len(train)))
    random.Random(seed).shuffle(indices)
    start = time.perf_counter()
    for field, dest in enumerate(storage):
        torch.cat([train[i][field] for i in indices], out=dest)
    return time.perf_counter() - start


def batch(storage, offset, size):
    return to_cuda(tuple(column[offset:offset + size] for column in storage))


def source_psnr(test):
    losses = [image.double().sub(target).div_(255).square_().mean() for _, image, target in test]
    return (-10 * torch.stack(losses).log10()).mean().item()


def first_step_checks(jobs, checkpoint, storage):
    eager = Job("eager", checkpoint, 1e-4)
    checks = []
    count = len(storage[0])
    for size in BATCH_SIZES:
        remainder = count % size
        starts = (0, count - remainder) if remainder else (0,)
        for start in starts:
            inputs = batch(storage, start, size)
            reference = eager.observe(inputs)
            for name, job in jobs.items():
                for check in check_step(name, job, inputs, reference):
                    checks.append((size, len(inputs[0]), *check))
            print(f"Verified all first gradients and Adam updates on {len(inputs[0])} images.", flush=True)
    return checks


def epoch(job, storage, size, test):
    job.reset()
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    for offset in range(0, len(storage[0]), size):
        losses.append(job.step(batch(storage, offset, size))[1])
    mse, psnr = evaluate(job, test)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return elapsed, mse, psnr, torch.stack(losses), job.total_update()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    check_archive(args.archive)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    with zipfile.ZipFile(args.archive) as archive:
        train = load_split(archive, "our485", 485)
        test = load_split(archive, "eval15", 15)
    print(f"Unprocessed test photographs: {source_psnr(test):.6f} dB.", flush=True)
    storage = [torch.empty((len(train), *col.shape[1:]), dtype=col.dtype, pin_memory=True) for col in train[0]]
    collate(train, storage, 17)
    with np.load(args.checkpoint) as checkpoint:
        jobs = {name: Job(name, checkpoint, 1e-4) for name in METHODS}
        checks = first_step_checks(jobs, checkpoint, storage)
    write_csv(args.output / "first-step.csv", ("batch_size", "actual_size", "method", "field", "relative_l2", "max_abs"),
              checks)
    initial = {}
    for name, job in jobs.items():
        job.reset()
        initial[name] = evaluate(job, test)[1]
    if max(initial.values()) - min(initial.values()) > 0.01:
        raise ValueError(f"Pretrained PSNR differs between methods: {initial}")

    method_order = random.Random(81)
    failures = []
    with (args.output / "epochs.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["round", "seed", "batch_size", "tail_size", "method", "order", "updates", "eval_images",
                         "host_collate_s", "train_and_eval_s", "total_s", "initial_psnr", "test_mse", "test_psnr",
                         "update_relative_l2", "max_relative_train_mse"])
        for trial in range(args.rounds):
            seed = (17, 43, 97)[trial % 3]
            packing = collate(train, storage, seed)
            sizes = BATCH_SIZES if trial % 2 == 0 else reversed(BATCH_SIZES)
            for size in sizes:
                names = list(METHODS)
                method_order.shuffle(names)
                results = {}
                for name in names:
                    results[name] = epoch(jobs[name], storage, size, test)
                    elapsed, _, psnr, _, _ = results[name]
                    print(f"Round {trial}, B={size}, {name}: {elapsed:.3f} s training and evaluation, {psnr:.4f} dB",
                          flush=True)
                _, _, _, expected_losses, expected_update = results["compiled"]
                scores = []
                for rank, name in enumerate(names):
                    elapsed, mse, psnr, losses, update = results[name]
                    update_error = difference(update, expected_update)[0]
                    loss_error = ((losses - expected_losses).abs() / expected_losses).max().item()
                    scores.append(psnr)
                    writer.writerow([trial, seed, size, len(train) % size, name, rank, len(losses), len(test), packing,
                                     elapsed, packing + elapsed, initial[name], mse, psnr, update_error, loss_error])
                    finite = np.isfinite([mse, psnr, update_error, loss_error]).all()
                    if not finite or update_error > 0.01 or loss_error > 0.003:
                        failures.append((trial, size, name, update_error, loss_error))
                if max(scores) - min(scores) > 0.1:
                    failures.append((trial, size, "test_psnr", scores))
                f.flush()
    if failures:
        raise AssertionError(f"Complete-job parity failed: {failures}")


if __name__ == "__main__":
    run()
