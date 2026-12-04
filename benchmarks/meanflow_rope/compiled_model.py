"""Compare corrected, fully compiled iMF velocity JVPs with and without the TTIR kernel."""

import argparse
import copy
import csv
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import random
import statistics
import time
from unittest.mock import patch

import torch
from torch.autograd import forward_ad

from kernels import _apply, generated, torch_apply
from model import load_model, model_inputs, relative, velocity_jvp


def fused_rotation(implementation):
    @torch.library.custom_op("meanflow_jvp::norm_rope_pair", mutates_args=())
    def norm_rope_pair(x: torch.Tensor, dx: torch.Tensor, w: torch.Tensor,
                       freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return implementation(x, dx, w, freq)

    @norm_rope_pair.register_fake
    def _(x, dx, w, freq):
        return torch.empty_like(x), torch.empty_like(x)

    def fused_norm(x, weight, freq):
        primal, tangent = forward_ad.unpack_dual(x)
        y, dy = norm_rope_pair(primal, tangent, weight, freq)
        return forward_ad.make_dual(y, dy)

    return fused_norm


def main(argv=None, *, case=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=15)
    args = parser.parse_args(argv)
    ref, imfDiT = load_model(args.upstream, args.checkpoint, "cuda")
    models = {"native": ref}
    timed_methods = {"native", "generated"} if case is None else {"native" if case.variant == "original" else "generated"}
    if case is None or case.variant != "original":
        kernel = generated if case is None else partial(generated, derivative=case.fwddiff(_apply))
        fused_norm = fused_rotation(kernel)
        models["generated"] = copy.deepcopy(ref)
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
            # Keep the corrected eager PyTorch model for checking every compiled variant.
            if name in timed_methods:
                jobs[name] = torch.compile(partial(velocity_jvp, net), fullgraph=True)
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "method", "round", "ms", "u_relative", "du_relative"])
        for seed in (17, 43, 97):
            vals = model_inputs(seed, "cuda")
            eager_u, eager_du = velocity_jvp(ref, *vals)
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
