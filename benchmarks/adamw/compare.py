"""Replay the native AdamW sweep and the OptDigits hypergradient on the same splits."""
import csv
from collections import defaultdict
from statistics import median
from types import SimpleNamespace

import numpy as np
import torch
from triton.experimental import autodiff, fwddiff

from adamw_reweight import validation_hypergradient
from bench_adamw import run_size


def compare(case):
    original = case.pipeline is None
    methods = ("hand",) if original else ("generated",)
    opts = SimpleNamespace(seed=17, repeats=15, ir_dir=None, blocks=(128, 256, 512, 1024), warps=(4, 8),
                           modes=("jvp", "vjp"))
    raw = case.output / "adamw.csv"
    with raw.open("w", newline="") as stream:
        writer = csv.writer(stream)
        for n in (1023, 65536, 1048576, 4194307):
            run_size(n, opts, writer, forward=fwddiff if original else case.fwddiff,
                     reverse=autodiff if original else case.autodiff, implementations=methods)
    samples = defaultdict(list)
    with raw.open() as stream:
        for row in csv.reader(stream):
            samples[(row[1], row[3], row[5], row[6])].append(float(row[-1]))
    for (n, mode, block, warps), times in samples.items():
        case.record(f"N={n} block={block} warps={warps}", f"step + {mode.upper()}",
                    "handwritten Triton" if original else "Triton AD", median(times))

    data = torch.as_tensor(np.loadtxt(case.assets["optdigits"], delimiter=","), device="cuda")
    x, labels = (data[:, :-1] / 16).float().contiguous(), data[:, -1].long()
    for seed in (17, 29, 43, 67, 97):
        us = validation_hypergradient(x, labels, seed, None if original else case.autodiff,
                                      lambda fn: case.time(fn))
        case.record(f"OptDigits seed={seed}", "one-step validation hypergradient",
                    "PyTorch autograd" if original else "Triton AD + PyTorch", us)
