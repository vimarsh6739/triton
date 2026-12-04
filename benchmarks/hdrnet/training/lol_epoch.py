"""Fine-tune HDRNet on the 485 paired LoL images and score the 15 held-out images."""

import argparse
import csv
import hashlib
import json
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from training.fit import Job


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Weights exported by training.export")
    parser.add_argument("archive", type=Path, help="Pinned lol_dataset.zip")
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    check_archive(args.archive)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    start = time.perf_counter()
    with zipfile.ZipFile(args.archive) as archive:
        train = load_split(archive, "our485", 485)
        test = load_split(archive, "eval15", 15)
    print(f"Decoded 500 paired photographs to host memory in {time.perf_counter()-start:.2f} s.", flush=True)
    with np.load(args.checkpoint) as checkpoint:
        jobs = {name: Job(name, checkpoint, 1e-4) for name in ("compiled", "cuda", "ttir")}
    initial = {}
    for name, job in jobs.items():
        for _ in range(3):
            job.step(to_cuda(train[0]))
        job.reset()
        initial[name] = evaluate(job, test)[1]
    if max(initial.values()) - min(initial.values()) > 0.01:
        raise ValueError(f"Pretrained models disagree in held-out PSNR: {initial}")
    print("Initial held-out PSNR", json.dumps(initial), flush=True)
    methods = list(jobs)
    order_rng = random.Random(81)
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["round", "seed", "method", "updates", "eval_images", "seconds", "initial_psnr", "test_mse", "test_psnr"])
        for trial in range(args.rounds):
            seed = (17, 43, 97)[trial % 3]
            samples = list(range(len(train)))
            random.Random(seed).shuffle(samples)
            order_rng.shuffle(methods)
            scores = []
            for name in methods:
                job = jobs[name]
                job.reset()
                torch.cuda.synchronize()
                start = time.perf_counter()
                for i in samples:
                    job.step(to_cuda(train[i]))
                mse, psnr = evaluate(job, test)
                elapsed = time.perf_counter() - start
                if not np.isfinite(psnr):
                    raise ValueError(f"Nonfinite held-out score for {name}")
                writer.writerow([trial, seed, name, len(train), len(test), elapsed, initial[name], mse, psnr])
                f.flush()
                print(trial, name, f"{elapsed:.3f} s, {psnr:.4f} dB", flush=True)
                scores.append(psnr)
            if max(scores) - min(scores) > 0.1:
                raise ValueError(f"Methods differ by more than 0.1 dB on {seed}: {scores}")


if __name__ == "__main__":
    main()
