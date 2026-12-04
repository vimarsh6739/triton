"""Time the original frozen gate and the complete upstream Qwen LoRA updates."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import benchmark
from compile_gate import frozen_vjp, kernel_from_upstream
import train_step
from writeback import produce_gradients


def compare(case):
    method = 'stock' if case.variant == 'original' else 'ad'
    ttir = case.output / 'frozen.ttir'
    if method == 'ad':
        kernel = kernel_from_upstream(Path(case.assets['source']).resolve())
        ttir.write_text(produce_gradients(frozen_vjp(kernel, case.pipeline), str(case.assets['opt'])))
    operator = case.output / 'gate.csv'
    benchmark.main(['--ttir', str(ttir), '--output', str(operator)], method=method)
    grouped = defaultdict(list)
    with operator.open() as f:
        for row in csv.DictReader(f):
            grouped[row['rows'], row['mode']].append(float(row['us']))
    for (rows, scope), times in grouped.items():
        case.record(f'{rows} gate rows', scope, method, median(times))
    for dataset in ('gsm8k', 'no_robots'):
        out = case.output / dataset
        train_step.main([str(case.assets['weights']), str(case.assets[dataset]), str(ttir), str(out),
                         '--repeat', '5', '--batch-size', '1'], method=method)
        stats = json.loads((out / 'run.json').read_text())
        with (out / 'quality.csv').open() as f:
            update_error = {r['mode']: float(r['relative_l2']) for r in csv.DictReader(f) if r['quantity'] == 'update'}
        failures = [row for row in stats['quality_failures'] if row[0] == method]
        worst = max((row[2] for row in failures), default=0)
        detail = f"update relative L2 {update_error[method]:.4g}, stock repeat {update_error['stock-repeat']:.4g}"
        if failures:
            detail += f'; exceeded 0.025 quality gate (max {worst:.4g})'
        case.record(stats['dataset'], 'complete LoRA optimizer step, wall time', method,
                    stats['median_wall_ms'][method] * 1000, check='failed' if failures else 'pass', detail=detail)
