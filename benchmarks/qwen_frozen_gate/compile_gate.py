"""Offline compile of FLA's unmodified gated RMSNorm for Qwen-shaped LoRA steps."""

import argparse
import ast
import hashlib
import os
import sys
import types
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, make_backend
from triton.experimental.autodiff import _autodiff_pipeline, _DiffSpec, _enzyme_version
from triton.runtime.jit import MockTensor, create_function_from_signature

from writeback import produce_gradients


def kernel_from_upstream(path):
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != '481d5f635ddda176c648fcd7f6625042d6c86662f1ee90b702366bf1a4079dfb':
        raise ValueError(f'This benchmark uses FLA commit 6511ea3, but the source SHA256 is {digest}')
    tree = ast.parse(source, str(path))
    name = 'layer_norm_gated_fwd_kernel'
    kernel, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    # Skip the FLA autotuner and heuristics, supply their chosen meta-arguments explicitly.
    kernel.decorator_list = [kernel.decorator_list[-1]]
    tree.body = [kernel]
    mod = types.ModuleType('fla_gate_rms_offline')
    mod.__dict__.update(__file__=str(path), triton=triton, tl=tl)
    sys.modules[mod.__name__] = mod
    exec(compile(tree, str(path), 'exec'), mod.__dict__)
    print(f'FLA source {digest}', flush=True)
    return getattr(mod, name)


def frozen_vjp(kernel, pipeline=None):
    target = GPUTarget('cuda', 120, 32)
    backend = make_backend(target)
    bf16 = MockTensor(torch.bfloat16)
    fp32 = MockTensor(torch.float32)
    config = dict(D=128, BT=16, BD=128, NB=1, ACTIVATION='silu', IS_RMS_NORM=True,
                  STORE_RESIDUAL_OUT=False, HAS_RESIDUAL=False, HAS_WEIGHT=True, HAS_BIAS=False)
    options = dict(num_warps=4)
    args = (bf16, bf16, bf16, bf16, None, None, None, None, fp32, 1.e-6, 4096)
    bind = create_function_from_signature(kernel.signature, kernel.params, backend)
    bound, specialization, raw_options = bind(*args, **config, **options)
    _, signature, constants, attrs = kernel._pack_args(backend, {**config, **options}, bound, specialization, raw_options)
    src = ASTSource(kernel, signature, constants, attrs)
    acts = tuple('enzyme_dup' if name in {'x', 'g', 'y'} else 'enzyme_const' for name in kernel.arg_names)
    runtime = tuple(name for name, ty in signature.items() if ty != 'constexpr')
    options_for_ad = {} if pipeline is None else {'stages': pipeline.stages}
    spec = _DiffSpec('ReverseModeCombined', tuple(kernel.arg_names), acts, runtime, _enzyme_version(), None, False,
                     **options_for_ad)
    with _autodiff_pipeline(spec):
        return triton.compile(src, target=target, options=options).asm['ttir']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help="FLA's fused_norm_gate.py")
    parser.add_argument('output', type=Path, help='generated frozen-scale kernel (.ttir)')
    parser.add_argument('--opt', default=os.getenv('ENZYME_OPT', 'enzymexlamlir-opt'))
    args = parser.parse_args()
    if args.output.suffix != '.ttir':
        parser.error('output must end in .ttir')
    generated = frozen_vjp(kernel_from_upstream(args.source.resolve()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(produce_gradients(generated, args.opt))
    compiled = triton.compile(str(args.output), target=GPUTarget('cuda', 120, 32), options=dict(num_warps=4))
    print(f"Generated {args.output}, SM120 cubin {len(compiled.asm['cubin'])} bytes")
