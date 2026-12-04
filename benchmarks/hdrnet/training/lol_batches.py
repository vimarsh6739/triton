"""Train one ordinary minibatch epoch on all 485 LoL pairs and score all 15 held-out images."""

import argparse
import csv
import hashlib
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from training.fit import Job, check_step, difference, write_csv

METHODS = ("compiled", "cuda", "ttir")


def check_archive(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != "419fddc48958cd0f5599939ee0248852a37ceb8bb738c9b9525e95b25a89de9a":
            raise ValueError("Unexpected LoL archive")


def load_split(archive, split, count):
    prefix = f"lol_dataset/{split}/low/"
    names = sorted(n for n in archive.namelist() if n.startswith(prefix) and n.endswith(".png"))
    if len(names) != count:
        raise ValueError(f"Expected {count} pairs in {split}, found {len(names)}")
    def read(name):
        with archive.open(name) as f, Image.open(f) as im:
            return im.convert("RGB")
    def host_tensor(image):
        return torch.from_numpy(np.array(image)).unsqueeze(0).pin_memory()

    pairs = []
    for name in names:
        image = read(name)
        target = read(name.replace("/low/", "/high/"))
        if image.size != target.size:
            raise ValueError(f"Unmatched image sizes for {name}")
        low = image.resize((256, 256), Image.Resampling.NEAREST)
        pairs.append(tuple(host_tensor(t) for t in (low, image, target)))
    return pairs


def to_cuda(pair):
    return tuple(t.cuda(non_blocking=True).float().div_(255) for t in pair)


@torch.no_grad()
def evaluate(job, test):
    losses = [job.objective(*to_cuda(pair))[1] for pair in test]
    losses = torch.stack(losses).double()
    return losses.mean().item(), (-10 * losses.log10()).mean().item()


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


def first_step_checks(jobs, checkpoint, storage, batch_sizes):
    eager = Job("eager", checkpoint, 1e-4)
    checks = []
    count = len(storage[0])
    for size in batch_sizes:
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


def run(argv=None, methods=METHODS, **job_options):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[4, 8])
    args = parser.parse_args(argv)
    if min(args.batch_sizes) < 1 or max(args.batch_sizes) > 485:
        parser.error("batch sizes must be between 1 and 485")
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
        jobs = {name: Job(name, checkpoint, 1e-4, **job_options) for name in methods}
        checks = first_step_checks(jobs, checkpoint, storage, args.batch_sizes)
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
            sizes = args.batch_sizes if trial % 2 == 0 else reversed(args.batch_sizes)
            for size in sizes:
                names = list(methods)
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
