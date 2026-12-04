"""Batched DFlash query gradients at the original six widths and four warp counts."""
import csv
import json
from statistics import median
from types import SimpleNamespace

from benchmark import measure_shape


def compare(case):
    method = 'hand' if case.variant == 'original' else 'generated'
    args = SimpleNamespace(rows=2048, launches=8, warmup=5, rounds=25, detach_shift=False, dump_ir=None)
    metadata = {}
    with (case.output / 'samples.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('rows', 'keys', 'warps', 'launches', 'round', 'method', 'us'))
        for keys in (2, 64, 256, 1024, 4096, 8192):
            for warps in ((2, 4, 8, 16) if keys == 4096 else (4,)):
                samples = measure_shape(args, keys, warps, writer, metadata, differentiate=case.autodiff, method=method)
                case.record(f'{keys} keys, {warps} warps', 'output + query VJP', method, median(samples[method]))
    (case.output / 'kernels.json').write_text(json.dumps(metadata, indent=2) + '\n')
