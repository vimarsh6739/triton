"""Check all gradients in the released 12-block RoPE-ViT-S on the PyTorch Hub dog."""

import argparse
import csv
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from benchmark import apply_cis, real
import kernels


class TrainableRotation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, freq, method):
        ctx.save_for_backward(x, freq)
        ctx.method = method
        return kernels.forward(x, freq, 14)

    @staticmethod
    def backward(ctx, seed):
        x, freq = ctx.saved_tensors
        dx, df = kernels.backward(x, freq, seed.contiguous(), 14, ctx.method)
        packed = torch.zeros_like(x)
        packed[:, 1:, :2] = dx.permute(1, 3, 0, 2, 4)
        return packed, df, None


def load_image(path, device):
    image = Image.open(path).convert("RGB")
    w, h = image.size
    scale = 256 / min(w, h)
    image = image.resize((round(w * scale), round(h * scale)), Image.Resampling.BILINEAR)
    w, h = image.size
    l, t = (w - 224) // 2, (h - 224) // 2
    pixels = (
        torch.from_numpy(np.asarray(image.crop((l, t, l + 224, t + 224))).copy()).to(device).float() / 255
    )
    return (
        (pixels - pixels.new_tensor([0.485, 0.456, 0.406])) / pixels.new_tensor([0.229, 0.224, 0.225])
    ).permute(2, 0, 1)[None]


def logits(weights, image, method, rotation):
    def linear(value, layer):
        return F.linear(value, weights[layer + ".weight"], weights[layer + ".bias"])

    def norm(value, layer):
        return F.layer_norm(value, (384,), weights[layer + ".weight"], weights[layer + ".bias"], 1e-6)

    x = F.conv2d(image, weights["patch_embed.proj.weight"], weights["patch_embed.proj.bias"], stride=16)
    x = torch.cat((weights["cls_token"], x.flatten(2).transpose(1, 2)), 1)
    freq = weights["freqs"].view(2, 12, 6, 32)
    if method == "published_torch":
        # In the release, one phase-table construction serves all twelve layers.
        raw = weights["freqs"]
        sums = weights["freqs_t_x"][:, None] @ raw[0].unsqueeze(-2) + weights["freqs_t_y"][:, None] @ raw[
            1
        ].unsqueeze(-2)
        phase = sums.view(12, 196, 6, 32).permute(0, 2, 1, 3)
        cis = torch.polar(torch.ones_like(phase), phase)
    for j in range(12):
        prefix = f"blocks.{j}."
        qkv = linear(norm(x, prefix + "norm1"), prefix + "attn.qkv").view(1, 197, 3, 6, 64)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        if method in ("ttir", "hand"):
            rq, rk = TrainableRotation.apply(qkv, freq[:, j], method).unbind()
        elif method == "registered_ttir":
            rq, rk = rotation(qkv, freq[:, j]).unbind()
        elif method == "published_torch":
            rq, rk = apply_cis(q[:, :, 1:], k[:, :, 1:], cis[j])
        else:
            rq, rk = rotation(
                q[:, :, 1:], k[:, :, 1:], freq[:, j], weights["freqs_t_x"], weights["freqs_t_y"]
            )
        q, k = torch.cat((q[:, :, :1], rq), 2), torch.cat((k[:, :, :1], rk), 2)
        probs = ((q * 0.125) @ k.transpose(-1, -2)).softmax(-1)
        mixed = (probs @ v).transpose(1, 2).reshape(1, 197, 384)
        x = x + weights[prefix + "gamma_1"] * linear(mixed, prefix + "attn.proj")
        mlp = linear(F.gelu(linear(norm(x, prefix + "norm2"), prefix + "mlp.fc1")), prefix + "mlp.fc2")
        x = x + weights[prefix + "gamma_2"] * mlp
    return linear(norm(x, "norm")[:, 0], "head")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument(
        "--whole-graph", action="store_true", help="Compare complete Inductor forward and backward graphs"
    )
    parser.add_argument(
        "--compile-complex", action="store_true", help="Also try compiling the published complex model"
    )
    args = parser.parse_args()
    if args.compile_complex and not args.whole_graph:
        parser.error("--compile-complex requires --whole-graph")
    src = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    image = load_image(args.image, "cuda")
    label = torch.tensor([258], device="cuda")  # Samoyed in ImageNet-1k.
    weights = {k: v.cuda().requires_grad_(k not in ("freqs_t_x", "freqs_t_y")) for k, v in src.items()}
    compiled = torch.compile(real, fullgraph=True, dynamic=False)
    opt = torch.optim.SGD([v for v in weights.values() if v.requires_grad], lr=1e-4, foreach=True)
    methods = ["published_torch", "compiled_real", "hand", "ttir"]

    def model_loss(method, rotation):
        def evaluate(weights, image, label):
            scores = logits(weights, image, method, rotation)
            return scores, F.cross_entropy(scores, label)

        return evaluate

    evaluate = {name: model_loss(name, compiled) for name in methods}
    if args.whole_graph:
        from registered import rotate_patches

        methods = ["published_torch", "ttir", "whole_real", "whole_ttir"]
        if args.compile_complex:
            methods.append("whole_published")
        for name, implementation, rotation in (
            ("whole_real", "whole_real", real),
            ("whole_ttir", "registered_ttir", rotate_patches),
            ("whole_published", "published_torch", None),
        ):
            evaluate[name] = torch.compile(
                model_loss(implementation, rotation), fullgraph=True, dynamic=False
            )

    def step(name):
        opt.zero_grad(set_to_none=True)
        scores, loss = evaluate[name](weights, image, label)
        loss.backward()
        opt.step()
        return scores, loss

    @torch.no_grad()
    def reset():
        for k, v in weights.items():
            v.copy_(src[k])
        torch.cuda.synchronize()

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "model-checks.csv").open("w", newline="") as cf:
        w = csv.writer(cf, lineterminator="\n")
        w.writerow(("method", "field", "relative_l2", "max_abs"))
        for name in methods:
            reset()
            print("Checking", name, flush=True)
            scores, loss = step(name)
            top1 = scores.argmax().item()
            print(name, "top1", top1, "loss", loss.item(), flush=True)
            current = {k: v.grad.detach().cpu() for k, v in weights.items() if v.requires_grad}
            current.update(logits=scores.detach().cpu(), loss=loss.detach().cpu())
            if name == methods[0]:
                reference = current
            for k, v in current.items():
                diff = v.double() - reference[k].double()
                err = (diff.norm() / reference[k].double().norm().clamp_min(1e-15)).item()
                w.writerow((name, k, err, diff.abs().max().item()))
                if not torch.isfinite(diff).all() or err > 0.002 or top1 != 258:
                    raise ValueError((name, k, err))
            cf.flush()
    if args.whole_graph:
        for name in methods:
            reset()
            step(name)
    rng = random.Random(54)
    with (args.output / "model-steps.csv").open("w", newline="") as tf:
        w = csv.writer(tf, lineterminator="\n")
        w.writerow(("round", "order", "method", "wall_ms", "loss", "top1"))
        for trial in range(args.rounds):
            names = methods.copy()
            rng.shuffle(names)
            for place, name in enumerate(names):
                reset()
                t = time.perf_counter()
                scores, loss = step(name)
                torch.cuda.synchronize()
                elapsed = 1e3 * (time.perf_counter() - t)
                w.writerow((trial, place, name, elapsed, loss.item(), scores.argmax().item()))
            tf.flush()


if __name__ == "__main__":
    main()
