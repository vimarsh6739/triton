"""Compile the DFlash sliding-window forward and its query-only VJP offline."""

import argparse
import ast
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import types
from contextlib import nullcontext
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, make_backend
from triton.experimental.autodiff import _autodiff_pipeline, _DiffSpec, _enzyme_version
from triton.runtime.jit import create_function_from_signature, MockTensor


SOURCE_SHA256 = "564212736ec4eb02e1566effff571d9c35402772598c4d190d07af09903c6d28"
TAPE_DIAGNOSTIC = "Dialect `memref' not found for custom op 'memref.alloc'"


def load_kernel(path, expected_digest):
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != expected_digest:
        raise ValueError(f"Expected source SHA256 {expected_digest}, got {digest}")
    # Load the original definitions with their upstream line numbers. The server
    # imports and the CUDA initialization at module scope need no execution.
    names = {"_get_block_sizes_for_extend_attention", "_fwd_kernel_unified", "tanh"}
    tree = ast.parse(source, filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    module = types.ModuleType("dflash_pinned_extend_attention")
    module.__dict__.update(__file__=str(path), triton=triton, tl=tl, _is_cuda=True, _is_hip=False,
                           CUDA_CAPABILITY=(12, 0))
    sys.modules[module.__name__] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


def compile_kernel(module, reverse, ir_dir, stages=None):
    kernel = module._fwd_kernel_unified
    dm, pe, dv, m, n, warps = module._get_block_sizes_for_extend_attention(128, 128)
    config = dict(SLIDING_WINDOW_SIZE=4095, logit_cap=0., xai_temperature_len=-1, Lq=128, Lv=128,
                  BLOCK_DMODEL=dm, BLOCK_DPE=pe, BLOCK_DV=dv, BLOCK_M=m, BLOCK_N=n,
                  IS_CAUSAL=False, USE_CUSTOM_MASK=False, HAS_SINK=False)
    options = dict(num_warps=warps, num_stages=1)
    target = GPUTarget("cuda", 120, 32)
    backend = make_backend(target)
    bind = create_function_from_signature(kernel.signature, kernel.params, backend)
    bf16, i32, i64 = (MockTensor(t) for t in (torch.bfloat16, torch.int32, torch.int64))
    # Contiguous BF16, four local Q heads, one local KV head under TP=8.
    # Q/KV indptr, KV indices, prefix lengths, three unused optional buffers, window starts.
    args = (bf16, bf16, bf16, bf16, i32, i64, i64, i32, None, None, None, i32,
            128**-0.5, 1., 4, 512, 128, 512, 128, 128, 128, 128, 128)
    bound, specialization, raw_options = bind(*args, **config, **options)
    _, signature, constants, attrs = kernel._pack_args(backend, {**config, **options}, bound, specialization,
                                                       raw_options)
    source = ASTSource(kernel, signature, constants, attrs)
    pipeline = nullcontext()
    if reverse:
        activities = tuple("enzyme_dup" if name in {"Q", "O"} else "enzyme_const" for name in kernel.arg_names)
        runtime = tuple(name for name, ty in signature.items() if ty != "constexpr")
        spec = _DiffSpec("ReverseModeCombined", tuple(kernel.arg_names), activities, runtime, _enzyme_version(),
                         tensor_shape=None, keep_temps=True, **({"stages": stages} if stages is not None else {}))
        pipeline = _autodiff_pipeline(spec)
    with pipeline:
        compiled = triton.compile(source, target=target, options=options)
    stage = "reverse" if reverse else "forward"
    if ir_dir:
        filename = "reverse.mlir" if reverse else "forward.ttir"
        (ir_dir / filename).write_text(compiled.asm["ttir"])
    print(f"{stage} compiled for SM120 ({len(compiled.asm['cubin'])} cubin bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the fork's extend_attention.py")
    parser.add_argument("--sha256", default=SOURCE_SHA256, help="expected source digest (defaults to the pinned fork)")
    parser.add_argument("--ir-dir", type=Path, help="save forward.ttir and the generated reverse MLIR")
    parser.add_argument("--reverse-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--placement", choices=("none", "pre", "post", "both"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    stages = None
    if args.placement is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from test_utils import Pipeline
        stages = Pipeline(args.placement).stages
    module = load_kernel(args.source.resolve(), args.sha256)
    if args.ir_dir:
        args.ir_dir.mkdir(parents=True, exist_ok=True)
    compile_kernel(module, args.reverse_worker, args.ir_dir, stages=stages)
    if args.reverse_worker:
        return 0

    # Triton's native MLIR diagnostic goes to stderr. Only classify that exact
    # failure; propagate the full diagnostics for any new compiler failure.
    with tempfile.TemporaryDirectory() as temp_dir:
        result = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--reverse-worker"],
                                env={**os.environ, "TMPDIR": temp_dir}, stderr=subprocess.PIPE, text=True)
        derivative = next(Path(temp_dir).glob("triton-enzyme-out-*.mlir"), None)
        if result.returncode and args.ir_dir and derivative:
            shutil.copyfile(derivative, args.ir_dir / "reverse.mlir")
        if result.returncode and derivative and TAPE_DIAGNOSTIC in result.stderr:
            print(f"Known reverse tape blocker: {TAPE_DIAGNOSTIC}", file=sys.stderr)
            return 2
        sys.stderr.write(result.stderr)
        return 1 if result.returncode else 0


if __name__ == "__main__":
    raise SystemExit(main())
