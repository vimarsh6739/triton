"""Compare full LoL and FiveK fits from the released HDRNet checkpoint."""
import csv
from functools import partial
from statistics import median

import torch

from training import lol_batches
from training.fivek import fit as fivek


def compare(case):
    checkpoint = str(case.assets["hdrnet_checkpoint"])
    method, kwargs = "cuda", {}
    if case.variant != "original":
        from triton_ad import _slice, slice_apply
        method = "ttir"
        kwargs["ttir_slice"] = partial(slice_apply, reverse=case.autodiff(_slice))
    # Both shipped drivers use compiled PyTorch to check the complete optimizer update.
    providers = ("compiled", method)
    labels = {"cuda": "handwritten CUDA", "compiled": "compiled PyTorch"} if method == "cuda" else {"ttir": "Triton AD"}
    out = case.output / "lol"
    lol_batches.run([checkpoint, str(case.assets["hdrnet_lol"]), str(out), "--rounds", "4"],
                    methods=providers, **kwargs)
    with (out / "epochs.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["round"]) > 0]
    for size in (4, 8):
        for name, label in labels.items():
            values = [float(r["train_and_eval_s"]) for r in rows if int(r["batch_size"]) == size and r["method"] == name]
            case.record(f"HDRNet LoL batch {size}", "one epoch, fit 485 pairs and evaluate 15", label,
                        median(values) * 1e6)

    for edge in (832, 1664):
        # Each original driver starts its own Dynamo shape-specialization budget.
        torch.compiler.reset()
        out = case.output / f"fivek-{edge}"
        fivek.main([checkpoint, str(case.assets["hdrnet_fivek"]), str(out), "--short-edge", str(edge),
                    "--rounds", "4"], methods=providers, **kwargs)
        with (out / "timings.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if int(r["trial"]) > 0]
        for name, label in labels.items():
            values = [float(r["training_and_eval_seconds"]) for r in rows if r["method"] == name]
            case.record(f"HDRNet FiveK {edge}px", "four epochs, fit eight pairs and evaluate three",
                        label, median(values) * 1e6)
