"""Time a complete fine-tuning job from the published HDRNet checkpoint."""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import triton
from PIL import Image
from torch.nn import functional as F
from triton.experimental.autodiff import _enzyme_version

from cuda_warp import slice_apply as cuda_slice
from torch_impl import slice_apply as torch_slice
from training.model import HDRNet
from triton_ad import slice_apply as triton_slice


class Job:
    def __init__(self, name, checkpoint, learning_rate, ttir_slice=triton_slice):
        self.net = HDRNet(checkpoint).cuda()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate, fused=True)
        self.initial = {k: p.detach().clone() for k, p in self.net.named_parameters()}
        if name in ("eager", "compiled"):
            def native(low, guide, image, target):
                grid = self.net.coefficient_grid(low)
                out = torch_slice(grid, guide, image)
                return out, F.mse_loss(out, target)

            operator = native if name == "eager" else torch.compile(native, fullgraph=True, dynamic=False)
        else:
            predictor = torch.compile(self.net.coefficient_grid, fullgraph=True, dynamic=False)
            slice_apply = {"cuda": cuda_slice, "ttir": ttir_slice}[name]
            loss = torch.compile(F.mse_loss, fullgraph=True, dynamic=False)

            def operator(low, guide, image, target):
                out = slice_apply(predictor(low), guide, image)
                return out, loss(out, target)

        # This Inductor build produces an incorrect color-matrix gradient in the full graph.
        # The guide runs in native PyTorch, and its forward/backward time is included for everyone.
        def objective(low, image, target):
            return operator(low, self.net.guide(image), image, target)

        self.objective = objective

    def reset(self):
        self.net.load_state_dict(self.initial)
        self.optimizer.state.clear()

    def step(self, inputs):
        self.optimizer.zero_grad(set_to_none=True)
        image, loss = self.objective(*inputs)
        loss.backward()
        self.optimizer.step()
        return image.detach(), loss.detach()

    def observe(self, inputs):
        self.reset()
        image, loss = self.step(inputs)
        result = {"rgb": image, "loss": loss}
        for name, param in self.net.named_parameters():
            result["grad/" + name] = param.grad.detach().clone()
            result["update/" + name] = param.detach() - self.initial[name]
        return result

    def total_update(self):
        deltas = (p.detach() - self.initial[k] for k, p in self.net.named_parameters())
        return torch.cat([p.flatten() for p in deltas])


def difference(actual, expected):
    a, b = actual.detach().double(), expected.detach().double()
    diff = a - b
    if not torch.isfinite(diff).all():
        raise ValueError("Found a nonfinite output or gradient")
    return (diff.norm() / b.norm().clamp_min(1e-20)).item(), diff.abs().max().item()


def write_csv(path, fields, rows):
    with path.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def gpu_image(array):
    return torch.from_numpy(array).to(device="cuda", dtype=torch.float32)[None] / 255


def check_step(name, job, inputs, reference):
    observed = job.observe(inputs)
    checks = []
    for field, value in observed.items():
        relative, absolute = difference(value, reference[field])
        checks.append((name, field, relative, absolute))
        if field.startswith("grad/") and relative > 0.005 and absolute > 2e-5:
            raise ValueError(f"{name} {field} differs from eager PyTorch: {relative}, {absolute}")
        if field in ("rgb", "loss") and relative > 1e-4:
            raise ValueError(f"{name} {field} differs from eager PyTorch: {relative}")
    # A vector over all learned weights also lets us compare updates to tiny individual weights.
    for group in ("grad/", "update/"):
        fields = [k for k in observed if k.startswith(group)]
        actual = torch.cat([observed[k].flatten() for k in fields])
        expected = torch.cat([reference[k].flatten() for k in fields])
        relative, absolute = difference(actual, expected)
        checks.append((name, group + "all", relative, absolute))
        if relative > 0.01 or not actual.norm().item():
            raise ValueError(f"{name} {group} relative error {relative}")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="NPZ from training.export")
    parser.add_argument("target", type=Path, help="supervised target image")
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    if min(args.steps, args.rounds) < 1:
        parser.error("steps and rounds must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False

    with np.load(args.checkpoint) as checkpoint, Image.open(args.target) as target_file:
        low, image = gpu_image(checkpoint["low"]), gpu_image(checkpoint["image"])
        height, width = image.shape[1:3]
        target = target_file.convert("RGB").resize((width, height), Image.Resampling.BOX)
        inputs = (low, image, gpu_image(np.array(target)))
        jobs = {name: Job(name, checkpoint, args.lr) for name in ("compiled", "cuda", "ttir")}
        oracle = Job("eager", checkpoint, args.lr)
        with torch.no_grad():
            grid, guide = oracle.net(low, image)
        tf_checks = {
            "reference_grid": difference(grid, torch.from_numpy(checkpoint["reference_grid"]).cuda()),
            "reference_guide": difference(guide, torch.from_numpy(checkpoint["reference_guide"]).cuda()),
        }
        for key, (relative, absolute) in tf_checks.items():
            if relative > 5e-5 or absolute > 1e-4:
                raise ValueError(f"Checkpoint mismatch for {key}: {relative}, {absolute}")
        metadata = {
            "input_sha256": str(checkpoint["image_sha256"]),
            "target_sha256": hashlib.sha256(args.target.read_bytes()).hexdigest(),
            "shape": [height, width],
            "parameters": sum(p.numel() for p in oracle.net.parameters()),
            "parameter_tensors": len(list(oracle.net.parameters())),
            "tensorflow_checks": tf_checks,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "triton": triton.__version__, "enzyme": _enzyme_version(),
            "gpu": torch.cuda.get_device_name(), "steps": args.steps,
            "rounds": args.rounds, "learning_rate": args.lr,
        }
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")

    checks = []
    reference = oracle.observe(inputs)
    for name, job in jobs.items():
        print(f"Checking {name} against eager PyTorch", flush=True)
        checks.extend(check_step(name, job, inputs, reference))
    del reference, oracle, grid, guide
    timings, losses = [], []
    rng = random.Random(73)
    names = list(jobs)
    for trial in range(-1, args.rounds):
        rng.shuffle(names)
        for name in names:
            job = jobs[name]
            job.reset()
            torch.cuda.synchronize()
            start = time.perf_counter()
            curve = [job.step(inputs)[1] for _ in range(args.steps)]
            torch.cuda.synchronize()
            elapsed_ms = 1e3 * (time.perf_counter() - start)
            if trial < 0:
                continue
            # Evaluate after the final update, using the same training-graph specialization.
            final = job.objective(*inputs)[1].detach()
            values = torch.stack([*curve, final]).cpu().tolist()
            if not all(np.isfinite(values)) or values[-1] >= values[0]:
                raise ValueError(f"{name} fine-tuning did not reduce the loss: {values}")
            timings.append((trial, name, args.steps, elapsed_ms))
            losses.extend((trial, name, step, v) for step, v in enumerate(values))
            print(f"{trial} {name}: {elapsed_ms:.2f} ms, MSE {values[0]:.6g} to {values[-1]:.6g}", flush=True)

    write_csv(args.output / "timings.csv", ("trial", "method", "updates", "job_wall_ms"), timings)
    write_csv(args.output / "loss.csv", ("trial", "method", "completed_updates", "mse"), losses)
    reference_curve = {(t, s): v for t, method, s, v in losses if method == "compiled"}
    reference_update = jobs["compiled"].total_update()
    for name, job in jobs.items():
        relative, absolute = difference(job.total_update(), reference_update)
        worst_loss = max(abs(v - reference_curve[t, s]) / reference_curve[t, s]
                         for t, method, s, v in losses if method == name)
        checks.append((name, "fit/update", relative, absolute))
        checks.append((name, "fit/max_relative_mse", worst_loss, ""))
        if relative > 0.01 or worst_loss > 0.003:
            raise ValueError(f"{name} fit mismatch: final update {relative}, loss trajectory {worst_loss}")
    write_csv(args.output / "checks.csv", ("method", "field", "relative_l2", "max_abs"), checks)


if __name__ == "__main__":
    main()
