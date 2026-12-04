"""Compare corrected, fully compiled iMF velocity JVPs with and without the TTIR kernel."""

import argparse
import copy
import csv
from contextlib import ExitStack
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

from kernels import generated, torch_apply
from model import SOURCE, relative


@torch.library.custom_op("meanflow_jvp::norm_rope_pair", mutates_args=())
def norm_rope_pair(x: torch.Tensor, dx: torch.Tensor, w: torch.Tensor,
                   freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return generated(x, dx, w, freq)


@norm_rope_pair.register_fake
def _(x, dx, w, freq):
    return torch.empty_like(x), torch.empty_like(x)


def fused_norm(x, weight, freq):
    primal, tangent = forward_ad.unpack_dual(x)
    y, dy = norm_rope_pair(primal, tangent, weight, freq)
    return forward_ad.make_dual(y, dy)


def call(model, z, dz, h, t, omega, lo, hi, label):
    with forward_ad.dual_level():
        u, _ = model.u_fn(forward_ad.make_dual(z, dz), t, forward_ad.make_dual(h, torch.ones_like(h)),
                          omega, lo, hi, label)
        return forward_ad.unpack_dual(u)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=15)
    args = parser.parse_args()
    if subprocess.check_output(["git", "-C", args.upstream, "rev-parse", "HEAD"], text=True).strip() != SOURCE:
        raise ValueError("Expected the pinned official PyTorch checkout")
    sys.path.insert(0, str(args.upstream.resolve()))
    from imf import iMeanFlow
    from models import imfDiT

    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    ref = iMeanFlow("imfDiT_B_2").eval().requires_grad_(False)
    ref.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    ref.cuda()
    ref.net.rope_freqs = ref.net.rope_freqs.cuda()
    models = {"native": ref, "generated": copy.deepcopy(ref)}
    args.output.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack, (args.output / "compiled-model.csv").open("w", newline="") as stream:
        # Apply the rotation inside each Q/K norm so the two variants cover exactly the same computation.
        stack.enter_context(patch.object(imfDiT, "apply_rotary_pos_emb", lambda x, unused_freq: x))
        jobs = {}
        for name, net in models.items():
            op = torch_apply if name == "native" else fused_norm
            freq = torch.view_as_real(net.net.rope_freqs)
            for block in [*net.net.shared_blocks, *net.net.u_heads]:
                for norm in (block.attn.q_norm, block.attn.k_norm):
                    stack.enter_context(patch.object(norm, "forward", partial(op, w=norm.weight, freq=freq)
                                                     if name == "native" else partial(op, weight=norm.weight, freq=freq)))
            jobs[name] = torch.compile(partial(call, net), fullgraph=True)
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "method", "round", "ms", "u_relative", "du_relative"])
        for seed in (17, 43, 97):
            rng = torch.Generator().manual_seed(seed)
            z = torch.randn((1, 4, 32, 32), generator=rng).cuda()
            dz = torch.randn(z.shape, generator=rng).cuda()
            vals = [z, dz, *[z.new_tensor([v]) for v in (0.35, 0.6, 7.5, 0.4, 0.65)], torch.tensor([207], device="cuda")]
            eager_u, eager_du = call(ref, *vals)
            errors = {}
            for name, job in jobs.items():
                u, du = job(*vals)
                errors[name] = [relative(u, eager_u), relative(du, eager_du)]
                if errors[name][0] > 3e-5 or errors[name][1] > 3e-4:
                    raise ValueError((seed, name, errors[name]))
                print("validated compiled model", name, errors[name], flush=True)
            samples = {name: [] for name in jobs}
            for rnd in range(args.rounds):
                order = list(jobs)
                random.Random(seed + rnd).shuffle(order)
                for name in order:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    jobs[name](*vals)
                    torch.cuda.synchronize()
                    ms = 1000 * (time.perf_counter() - start)
                    samples[name].append(ms)
                    writer.writerow([seed, name, rnd, ms, *errors[name]])
                stream.flush()
            print(seed, {n: round(statistics.median(s), 3) for n, s in samples.items()}, flush=True)


if __name__ == "__main__":
    main()
