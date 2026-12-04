"""Run upstream Liger SwiGLU and MLP with each generated pullback."""
from statistics import median

import torch

from liger_swiglu import check_mlp, run


def compare(case):
    shapes = [(32, 256, 1.), (128, 1024, 1.), (256, 14336, 1.), (37, 781, .625), (3072, 12288, 1.)]
    for rows, width, scale in shapes:
        production = rows == 3072
        methods = ('liger',) if case.variant == 'original' else ('generated',)
        if production and case.variant != 'original':
            methods += ('discard', 'read_seed', 'overwrite', 'donate', 'stable')
        for dtype in ((torch.bfloat16,) if production else (torch.float32, torch.bfloat16, torch.float16)):
            errors, samples = run(rows, width, dtype, scale, 25, methods=methods, pipeline=case.pipeline,
                                  opt=case.assets.get('opt'))
            for method, times in samples.items():
                case.record(f'{rows}×{width} {dtype}', 'SwiGLU forward + backward', method,
                            median(times), detail=f'max relative L2 {max(errors[method]):.3g}')
    check_mlp(case=case)
