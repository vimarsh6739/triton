"""Differentiate all next-token logits of Qwen3.5-0.8B along one changed embedding."""

import argparse
import csv
from contextlib import ExitStack, contextmanager
from pathlib import Path
import random
import sys
import time
from unittest.mock import patch

import torch
from tokenizers import Tokenizer
from torch.autograd import forward_ad
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf


CASES = (
    ("France", "Japan", " Paris", " Tokyo"),
    ("Italy", "Spain", " Rome", " Madrid"),
    ("Germany", "China", " Berlin", " Beijing"),
)


@contextmanager
def use_delta_rule(blocks, method, jvp_kernel=None):
    if method in ("native", "compiled_native"):
        fn = hf.torch_recurrent_gated_delta_rule
    else:
        from fla.ops.gated_delta_rule.custom_ops import chunk_gated_delta_rule_jvp_op
        from kernels import recurrent_jvp

        if jvp_kernel is None:
            jvp_kernel = recurrent_jvp

        def fn(q, k, v, *, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel):
            if initial_state is not None or output_final_state or not use_qk_l2norm_in_kernel:
                raise ValueError("Expected the Qwen prefill path with normalized Q and K")
            primals, directions = [], []
            for arg in (hf.l2norm(q), hf.l2norm(k), v, g, beta):
                value, tangent = forward_ad.unpack_dual(arg)
                primals.append(value.contiguous())
                directions.append(tangent.contiguous().unsqueeze(0))
            if method == "fla":
                value, derivative = chunk_gated_delta_rule_jvp_op(*primals, *directions)
            else:
                value, derivative = jvp_kernel(primals, directions, hand=method == "hand")
            return forward_ad.make_dual(value, derivative[0]), None

    with ExitStack() as patches:
        for block in blocks:
            patches.enter_context(patch.object(block, "chunk_gated_delta_rule", fn))
        yield


def relative(actual, reference):
    return ((actual.double() - reference.double()).norm() / reference.double().norm()).item()


def inputs(tokenizer, embed, device, source, target):
    def ids(token):
        return tokenizer.encode(f"The capital of {token} is", add_special_tokens=False).ids
    before, after = ids(source), ids(target)
    if len(before) != len(after) or sum(x != y for x, y in zip(before, after)) != 1:
        raise ValueError((before, after))
    src, dst = (embed(torch.tensor([i], device=device)) for i in (before, after))
    return src, dst - src


def jvp(logits, src, direction):
    with forward_ad.dual_level():
        result = logits(forward_ad.make_dual(src, direction))
        return forward_ad.unpack_dual(result)


def open_csv(stack, path, fields):
    writer = csv.writer(stack.enter_context(path.open("w", newline="")), lineterminator="\n")
    writer.writerow(fields)
    return writer


def compare(args, model, blocks, tokenizer, *, timed_methods=None, jvp_kernel=None):
    decoder = model.model.language_model
    methods = ["native"] if args.native_only else ["fla", "hand", "ttir"]
    if args.compile_native:
        methods = ["compiled_native"]
    if timed_methods is not None:
        methods = timed_methods

    def logits(x):
        # Regular, unpacked text has the same position in all three rotary axes.
        pos = torch.arange(x.shape[1], device=x.device).expand(3, 1, -1)
        hidden = decoder(inputs_embeds=x, position_ids=pos, use_cache=False).last_hidden_state
        return model.lm_head(hidden[:, -1]).squeeze(0)

    def model_jvp(x, dx):
        return jvp(logits, x, dx)

    measured_jvp = model_jvp
    if args.compile_native:
        measured_jvp = torch.compile(model_jvp, fullgraph=True, dynamic=False, backend=args.compile_backend)
    sync = torch.cuda.synchronize if args.device == "cuda" else lambda: None

    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as files:
        checks = open_csv(files, args.output / "checks.csv",
                          ["source", "target", "method", "logits_relative", "jvp_relative", "jvp_cosine"])
        differences = open_csv(files, args.output / "differences.csv",
                               ["source", "target", "step", "native_jvp_relative"])
        curve = open_csv(files, args.output / "interpolation.csv", ["source", "target", "answer", "fraction", "logit"])
        slopes = open_csv(files, args.output / "method_slopes.csv", ["source", "target", "method", "answer", "local_slope"])
        timings = open_csv(files, args.output / "timings.csv",
                           ["source", "target", "round", "method", "dispatch", "ms"])
        for source, target, previous, replacement in CASES[:args.cases]:
            x, dx = inputs(tokenizer, decoder.embed_tokens, args.device, source, target)
            with use_delta_rule(blocks, "native"):
                value_ref, tangent_ref = jvp(logits, x, dx)
                if tangent_ref.shape != (248320,) or tangent_ref.norm() == 0:
                    raise ValueError("Expected a nonzero slope for every-logit output vector")
                answers = {}
                for answer in (previous, replacement):
                    token, = tokenizer.encode(answer, add_special_tokens=False).ids
                    answers[answer] = token
                    slopes.writerow((source, target, "native", answer, tangent_ref[token].item()))
                for fraction in (0., .25, .5, .75, 1.):
                    interpolated = value_ref if fraction == 0 else logits(x + fraction * dx)
                    for answer, token in answers.items():
                        curve.writerow((source, target, answer, fraction, interpolated[token].item()))
                fd_errors = []
                for step in (0.02, 0.005, 0.001):
                    fd = (logits(x + step * dx) - logits(x - step * dx)) / (2 * step)
                    fd_errors.append(relative(fd, tangent_ref))
                    differences.writerow((source, target, step, fd_errors[-1]))
                if min(fd_errors) > 0.02:
                    raise AssertionError((source, "finite difference", fd_errors))
            graphs = {}
            for method in methods:
                with use_delta_rule(blocks, method, jvp_kernel):
                    value, tangent = measured_jvp(x, dx)
                    if method != "native":  # The reference slopes were recorded above.
                        for answer, token in answers.items():
                            slopes.writerow((source, target, method, answer, tangent[token].item()))
                    errors = relative(value, value_ref), relative(tangent, tangent_ref)
                    cosine = torch.nn.functional.cosine_similarity(tangent.double(), tangent_ref.double(), dim=0)
                    print(source, target, method, errors, flush=True)
                    checks.writerow((source, target, method, *errors, cosine.item()))
                    if not (errors[0] < .02 and errors[1] < .02):
                        raise AssertionError((method, errors))
                    # HF constructs a pageable CPU scalar inside its eager recurrence.
                    # Time that implementation eagerly because CUDA graph capture rejects the copy.
                    if args.cuda_graphs and method != "native":
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            graph_result = measured_jvp(x, dx)
                        graph.replay()
                        for out, ref in zip(graph_result, (value, tangent)):
                            torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
                        graphs[method] = graph, graph_result
            for trial in range(args.rounds):
                order = methods.copy()
                random.Random(442 + trial).shuffle(order)
                for method in order:
                    with use_delta_rule(blocks, method, jvp_kernel):
                        sync()
                        start = time.perf_counter_ns()
                        measured_jvp(x, dx)
                        sync()
                        timings.writerow((source, target, trial, method, "eager", (time.perf_counter_ns() - start) / 1e6))
                    if method in graphs:
                        graph, _ = graphs[method]
                        start_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        start_event.record()
                        for _ in range(3):
                            graph.replay()
                        end_event.record()
                        end_event.synchronize()
                        timings.writerow((source, target, trial, method, "graph", start_event.elapsed_time(end_event) / 3))
            print(source, "done", fd_errors, flush=True)


def main(argv=None, *, case=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--compile-native", action="store_true", help="time the full native PyTorch JVP with Inductor")
    parser.add_argument("--compile-backend", choices=["inductor", "eager", "aot_eager"], default="inductor")
    parser.add_argument("--cuda-graphs", action="store_true", help="also time replay of each complete text-decoder JVP")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--cases", type=int, default=len(CASES), choices=[1, 2, 3])
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gated_delta_jvp"))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    with patch.object(hf, "FusedRMSNormGated", None), patch.object(hf, "causal_conv1d_fn", None):
        model = hf.Qwen3_5ForConditionalGeneration.from_pretrained(
            args.weights, dtype=torch.float32, attn_implementation="eager", local_files_only=True,
        ).eval().requires_grad_(False).to(args.device)
    blocks = [block for block in model.modules() if isinstance(block, hf.Qwen3_5GatedDeltaNet)]
    assert len(blocks) == 18 and len(model.model.language_model.layers) == 24
    tokenizer = Tokenizer.from_file(str(args.weights / "tokenizer.json"))
    # All prompts are unpadded and share a fixed prefix length. Build the HF
    # causal mask on the first call, outside CUDA capture, and reuse it.
    make_mask = hf.create_causal_mask
    masks = {}

    def causal_mask(**kwargs):
        length = kwargs["inputs_embeds"].shape[1]
        if length not in masks:
            masks[length] = make_mask(**kwargs)
        return masks[length]

    with torch.no_grad(), patch.object(hf, "create_causal_mask", causal_mask):
        methods, kernel = None, None
        if case is not None:
            methods = ["native", "fla"] if case.variant == "original" else ["ttir"]
            if case.variant != "original":
                from functools import partial
                from kernels import recurrence, recurrent_jvp

                kernel = partial(recurrent_jvp, derivative=case.fwddiff(recurrence))
        compare(args, model, blocks, tokenizer, timed_methods=methods, jvp_kernel=kernel)


if __name__ == "__main__":
    main()
