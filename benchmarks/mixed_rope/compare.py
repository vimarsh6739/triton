"""Compare the full RoPE-ViT SGD step against the published complex rotation."""
import csv
from collections import defaultdict
from statistics import median

from benchmark import main as operator
from model_step import main as train


def compare(case):
    method = "published_torch" if case.variant == "original" else "ttir"
    train(["--upstream", str(case.assets["rope_vit"]), str(case.assets["rope_checkpoint"]),
          str(case.assets["rope_image"]), "--output", str(case.output)],
         pipeline=case.pipeline, timed_methods=[method])
    with (case.output / "model-steps.csv").open() as stream:
        times = [float(row["wall_ms"]) * 1000 for row in csv.DictReader(stream)]
    case.record("RoPE-ViT Small, batch 1", "classifier SGD step", method, median(times),
                detail="Checked logits, loss and all parameter gradients against published PyTorch.")

    operator(["--output", str(case.output)], case=case)
    groups = defaultdict(list)
    with (case.output / "timings.csv").open() as stream:
        for row in csv.DictReader(stream):
            groups[row["batch"], row["patch_side"], row["dtype"], row["method"]].append(float(row["us"]))
    for (batch, side, dtype, method), times in groups.items():
        case.record(f"batch {batch}, {side}×{side}, {dtype}", "rotation forward and VJP", method, median(times),
                    detail="Q, K and frequency gradient checked against FP64.")
