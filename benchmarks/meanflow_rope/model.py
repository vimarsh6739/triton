"""Measure the input/time JVP of the released iMF-B/2 velocity predictor."""

import argparse
import csv
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

import torch
from torch.autograd import forward_ad

from kernels import _apply, generated


SOURCE = "04687983e821b3ad01f54f03dc44194a33c20c54"


def relative(result, reference):
    return ((result - reference).double().norm() / reference.double().norm()).item()


def safe_rotation(x, freqs):
    pairs = torch.view_as_complex(x.unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * freqs[None, :, None, :]).flatten(-2)


@contextmanager
def use_method(method, model, module, generated_jvp=generated):
    with ExitStack() as stack:
        if method == "corrected":
            stack.enter_context(patch.object(module, "apply_rotary_pos_emb", safe_rotation))
        elif method in ("generated", "hand"):
            freq = torch.view_as_real(model.net.rope_freqs)
            inner = partial(generated_jvp, hand=method == "hand")

            def normalize_rotate(x, *, weight):
                primal, tangent = forward_ad.unpack_dual(x)
                y, dy = inner(primal, tangent, weight, freq)
                return forward_ad.make_dual(y, dy)

            for block in [*model.net.shared_blocks, *model.net.u_heads]:
                for norm in (block.attn.q_norm, block.attn.k_norm):
                    stack.enter_context(patch.object(norm, "forward", partial(normalize_rotate, weight=norm.weight)))
            stack.enter_context(patch.object(module, "apply_rotary_pos_emb", lambda x, unused_freq: x))
        elif method != "released":
            raise ValueError(method)
        yield


def load_model(upstream, checkpoint, device):
    if subprocess.check_output(["git", "-C", upstream, "rev-parse", "HEAD"], text=True).strip() != SOURCE:
        raise ValueError("Expected the pinned official PyTorch checkout")
    sys.path.insert(0, str(upstream.resolve()))
    from imf import iMeanFlow
    from models import imfDiT

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model = iMeanFlow("imfDiT_B_2").eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device)
    model.net.rope_freqs = model.net.rope_freqs.to(device)
    return model, imfDiT


def model_inputs(seed, device):
    rng = torch.Generator().manual_seed(seed)
    z = torch.randn((1, 4, 32, 32), generator=rng).to(device)
    dz = torch.randn(z.shape, generator=rng).to(device)
    t, r, omega, lo, hi = (z.new_tensor([v]) for v in (0.6, 0.25, 7.5, 0.4, 0.65))
    return z, dz, t - r, t, omega, lo, hi, torch.tensor([207], device=device)


def velocity_jvp(model, z, dz, h, t, omega, lo, hi, label):
    with forward_ad.dual_level():
        u, _ = model.u_fn(forward_ad.make_dual(z, dz), t, forward_ad.make_dual(h, torch.ones_like(h)),
                          omega, lo, hi, label)
        return forward_ad.unpack_dual(u)


def main(argv=None, *, timed_methods=None, differentiate=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 43, 97])
    args = parser.parse_args(argv)
    model, imfDiT = load_model(args.upstream, args.checkpoint, args.device)
    methods = ["released", "corrected"]
    if args.device == "cuda":
        methods += ["hand", "generated"]
    if timed_methods is not None:
        methods = timed_methods
    generated_jvp = generated if differentiate is None else partial(generated, derivative=differentiate(_apply))
    sync = torch.cuda.synchronize if args.device == "cuda" else lambda: None
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "model.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "method", "round", "ms", "u_relative", "du_relative",
                         "fd1_relative", "fd2_relative", "target_relative"])
        for seed in args.seeds:
            vals = model_inputs(seed, args.device)
            z, dz, h, t, omega, lo, hi, label = vals
            evaluate = partial(velocity_jvp, model, *vals)

            def primal(z, h):
                return model.u_fn(z, t, h, omega, lo, hi, label)[0]

            with use_method("corrected", model, imfDiT):
                u_ref, du_ref = evaluate()
                fd = [(primal(z + step * dz, h + step) - primal(z - step * dz, h - step)) / (2 * step)
                      for step in (0.0005, 0.001)]
            target_ref = u_ref + h * du_ref
            checks = {}
            samples = {name: [] for name in methods}
            for name in methods:
                with use_method(name, model, imfDiT, generated_jvp):
                    u, du = evaluate()
                    checks[name] = [relative(u, u_ref), relative(du, du_ref), relative(du, fd[0]),
                                    relative(du, fd[1]), relative(u + h * du, target_ref)]
                    if name != "released" and (checks[name][0] > 3e-5 or checks[name][1] > 3e-4):
                        raise ValueError((name, checks[name]))
                    if name == "corrected" and min(checks[name][2:4]) > 0.02:
                        raise ValueError(("finite difference", seed, checks[name]))
                    sync()
            order = methods.copy()
            for i in range(args.rounds):
                random.Random(seed + i).shuffle(order)
                for name in order:
                    with use_method(name, model, imfDiT, generated_jvp):
                        sync()
                        start = time.perf_counter()
                        evaluate()
                        sync()
                        ms = (time.perf_counter() - start) * 1e3
                    samples[name].append(ms)
                    writer.writerow([seed, name, i, ms, *checks[name]])
                stream.flush()
            for name in methods:
                print(seed, name, round(statistics.median(samples[name]), 3), checks[name], flush=True)


if __name__ == "__main__":
    main()
