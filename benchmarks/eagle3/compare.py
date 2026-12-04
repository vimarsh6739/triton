"""Time the pinned SGLang grouped decode and compare the split-merge pullback."""
from pathlib import Path

from decode import check_decode, check_merge, load_kernel
from llm_passes import save_schedule, unrolled_ad


def compare(case):
    kernel = load_kernel(Path(case.assets['source']))
    reverse = None
    if case.variant == 'original':
        for prefix, splits in ((127, 1), (511, 4)):
            check_decode(kernel, prefix, splits, case)
    else:
        schedule = save_schedule(case.output, Path(__file__).with_name('unroll_splits.mlir').read_text())
        reverse = unrolled_ad(case.autodiff, kernel._fwd_kernel_stage2, pre_ad=schedule)
    for tokens, splits, active in ((512, 4, 4), (37, 4, 2), (127, 2, 2)):
        check_merge(reverse, tokens, splits, active, case)
