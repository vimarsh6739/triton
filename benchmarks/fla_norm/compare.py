"""Compare the upstream FLA pullback, Triton AD, and the original complete KDA operator."""
from statistics import median

from bench import SHAPES, check, make_inputs, reference, run, time_graphs
import kda


def compare(case):
    opt = str(case.assets['opt'])
    original = case.variant == 'original'
    methods = ('fla', 'paired-fla') if original else ('combined', 'paired-ad', 'paired-ad-finite', 'paired-ad-fold')
    for label, (shape, dtype) in SHAPES.items():
        xs, seeds = make_inputs(shape, dtype, 71)
        truth = reference(xs, seeds)
        methods_on_input = {m: lambda m=m: run(m, xs, seeds, 16, 4, opt, case.pipeline) for m in methods}
        for fn in methods_on_input.values():
            check(fn(), truth, dtype)
        times, outputs = time_graphs(methods_on_input, repeats=25, launches=4, seed=71)
        for name, values in outputs.items():
            check(values, truth, dtype)
            case.record(label, 'Q/K normalization + pullback', name, median(times[name]))
    kda.main(['--output', str(case.output / 'kda.csv'), '--opt', opt], case=case)
