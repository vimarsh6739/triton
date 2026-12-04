"""Emit a VJP returning fresh dx and dg for FLA's contiguous Qwen gated norm."""

import argparse
import os
import subprocess
from pathlib import Path

import triton
from jaxlib.mlir import ir
from jaxlib.triton import dialect as tt
from triton.backends.compiler import GPUTarget


def operand_path(value, args):
    path = []
    while value not in args:
        op = value.owner
        if op.name not in ('tt.addptr', 'tt.splat', 'tt.broadcast'):
            raise ValueError(f'Unexpected pointer producer {op.name}')
        path.append((op.name, tuple(op.operands[1:])))
        value = op.operands[0]
    return args.index(value), path


def produce_gradients(source, optimizer):
    def opt(source, *passes):
        return subprocess.check_output([optimizer, *passes], input=source, text=True)

    generic = opt(source, '--strip-debuginfo', '--mlir-print-op-generic')
    with ir.Context() as context:
        context.allow_unregistered_dialects = True
        tt.register_dialect(context)
        mod = ir.Module.parse(generic)
        fn, = mod.body.operations
        block, = fn.regions[0].blocks
        args = list(block.arguments)
        accesses = {}
        barrier, = [op for op in block.operations if op.name == 'gpu.barrier']
        for op in block.operations:
            if isinstance(op, (tt.LoadOp, tt.StoreOp, tt.AtomicRMWOp)):
                arg, path = operand_path(op.ptr, args)
                if (arg, op.name) in accesses:
                    raise ValueError(f'Unexpected duplicate {op.name} on argument {arg}')
                accesses[arg, op.name] = op, path
        expected = {(0, 'tt.load'), (1, 'tt.atomic_rmw'), (2, 'tt.load'),
                    (3, 'tt.atomic_rmw'), (4, 'tt.store'), (5, 'tt.load'),
                    (5, 'tt.store'), (6, 'tt.load'), (7, 'tt.store')}
        if len(args) != 10 or accesses.keys() != expected:
            raise ValueError('Expected FLA frozen-weight RMSNorm memory ABI')
        # Pinned row/column mapping gives every valid index a unique owner.
        # This specialization requires distinct dense tensors and fresh outputs.
        categories = [(a, k) for a, k in expected if a <= 5]
        match, path = accesses[0, 'tt.load']
        if any(accesses[key][1] != path or accesses[key][0].mask != match.mask for key in categories):
            raise ValueError('Expected identical tile pointer offsets and masks')
        for slot in (1, 3):
            op, _ = accesses[slot, 'tt.atomic_rmw']
            if int(op.atomic_rmw_op) != tt.RMWOp.FADD or list(op.result.uses):
                raise ValueError('Expected additive adjoint accumulation')
            tt.StoreOp(op.ptr, op.val, mask=op.mask, ip=ir.InsertionPoint(op), loc=op.location)
            op.erase()
        for key in [(4, 'tt.store'), (5, 'tt.store'), (7, 'tt.store')]:
            accesses[key][0].erase()
        barrier.erase()
        mod.operation.verify()
        return opt(mod.operation.get_asm(print_generic_op_form=True), '--canonicalize', '--cse', '--strip-debuginfo')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--opt', default=os.getenv('ENZYME_OPT', 'enzymexlamlir-opt'))
    parser.add_argument('--warps', type=int, default=4)
    args = parser.parse_args()
    optimized = produce_gradients(args.input.read_text(), args.opt)
    args.output.write_text(optimized)
    result = triton.compile(str(args.output), target=GPUTarget('cuda', 120, 32), options=dict(num_warps=args.warps))
    print(f'{len(result.asm["cubin"])} cubin bytes, {optimized.count("tt.store ")} stores, {optimized.count("tt.atomic_rmw")} atomics')
