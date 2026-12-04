"""Check all gradients in the released 12-block RoPE-ViT-S on the PyTorch Hub dog."""

import argparse
import csv
from pathlib import Path
import random
import sys
import time

from torchvision.transforms import functional as TF
from PIL import Image
import torch
from torch.nn import functional as F

from benchmark import real
import kernels


class TrainableRotation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, freq, method, pipeline):
        ctx.save_for_backward(x, freq)
        ctx.method = method
        ctx.pipeline = pipeline
        return kernels.forward(x, freq, 14)

    @staticmethod
    def backward(ctx, seed):
        x, freq = ctx.saved_tensors
        dx, df = kernels.backward(x, freq, seed.contiguous(), 14, ctx.method, pipeline=ctx.pipeline)
        packed = torch.zeros_like(x)
        packed[:, 1:, :2] = dx.permute(1, 3, 0, 2, 4)
        return packed, df, None, None


def load_image(path, device):
    image = Image.open(path).convert("RGB")
    w, h = image.size
    scale = 256 / min(w, h)
    w, h = round(w * scale), round(h * scale)
    image = TF.resize(image, [h, w])
    image = TF.crop(image, (h - 224) // 2, (w - 224) // 2, 224, 224)
    return TF.normalize(TF.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])[None].to(device)


def configure(model, method, original_phase, torch_rotation, pipeline=None):
    # The published model passes one phase table to each block. AD and real
    # PyTorch compute their own phase from that layer's two learned frequencies.
    def layer_frequencies(freqs, tx, ty):
        return freqs.unflatten(-1, (model.num_heads, -1)).transpose(0, 1)

    def rotate(qkv, freq):
        if method in ("ttir", "hand"):
            packed = qkv.permute(1, 3, 0, 2, 4)
            return TrainableRotation.apply(packed, freq, method, pipeline).unbind()
        return torch_rotation(qkv[0, :, :, 1:], qkv[1, :, :, 1:], freq, model.freqs_t_x, model.freqs_t_y)

    native = method == "published_torch"
    model.compute_cis = original_phase if native else layer_frequencies
    for block in model.blocks:
        block.attn.rotate_patches = None if native else rotate


def main(argv=None, *, pipeline=None, timed_methods=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="pinned rope-vit checkout with rotation.patch applied")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args(argv)
    src = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    sys.path.insert(0, str(args.upstream.resolve()))
    from models.vit_rope import RoPEAttention, rope_mixed_deit_small_patch16_LS

    if "rotate_patches" not in RoPEAttention.forward.__code__.co_names:
        parser.error("apply rotation.patch to the pinned RoPE-ViT checkout first")
    model = rope_mixed_deit_small_patch16_LS().eval().to(args.device)
    model.load_state_dict(src, strict=True)
    image = load_image(args.image, args.device)
    label = torch.tensor([258], device=args.device)
    original_phase = model.compute_cis
    torch_rotation = torch.compile(real, fullgraph=True, dynamic=False) if args.device == "cuda" else real
    methods = ["published_torch", "compiled_real", "hand", "ttir"] if args.device == "cuda" else ["published_torch", "real"]
    timed_methods = methods if timed_methods is None else timed_methods
    opt = torch.optim.SGD(model.parameters(), lr=1e-4, foreach=True)
    sync = torch.cuda.synchronize if args.device == "cuda" else lambda: None

    def step():
        opt.zero_grad(set_to_none=True)
        scores = model(image)
        loss = F.cross_entropy(scores, label)
        loss.backward()
        opt.step()
        return scores, loss

    def prepare(method):
        model.load_state_dict(src)
        configure(model, method, original_phase, torch_rotation, pipeline)
        sync()

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "model-checks.csv").open("w", newline="") as cf:
        w = csv.writer(cf, lineterminator="\n")
        w.writerow(("method", "field", "relative_l2", "max_abs"))
        for name in dict.fromkeys(["published_torch", *timed_methods]):
            prepare(name)
            scores, loss = step()
            print(name, "top1", scores.argmax().item(), "loss", loss.item(), flush=True)
            current = {k: v.grad.detach().cpu() for k, v in model.named_parameters()}
            current.update(logits=scores.detach().cpu(), loss=loss.detach().cpu())
            if name == methods[0]:
                reference = current
            for k, v in current.items():
                diff = v.double() - reference[k].double()
                err = (diff.norm() / reference[k].double().norm().clamp_min(1e-15)).item()
                w.writerow((name, k, err, diff.abs().max().item()))
                if not torch.isfinite(diff).all() or err > 0.002 or scores.argmax().item() != 258:
                    raise ValueError((name, k, err))
    rng = random.Random(54)
    with (args.output / "model-steps.csv").open("w", newline="") as tf:
        w = csv.writer(tf, lineterminator="\n")
        w.writerow(("round", "order", "method", "wall_ms", "loss", "top1"))
        for trial in range(args.rounds):
            names = list(timed_methods)
            rng.shuffle(names)
            for place, name in enumerate(names):
                prepare(name)
                t = time.perf_counter()
                scores, loss = step()
                sync()
                elapsed = 1e3 * (time.perf_counter() - t)
                w.writerow((trial, place, name, elapsed, loss.item(), scores.argmax().item()))
            tf.flush()


if __name__ == "__main__":
    main()
