"""Plot paired time ratios for single operators and real training steps."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(rows, key, method_key, value_key):
    times = {name: {} for name in ('stock', 'ad', 'hand', 'stock-frozen')}
    for row in rows:
        times[row[method_key]][int(row[key])] = float(row[value_key])
    rounds = sorted(times['stock'])
    for method in ('ad', 'hand', 'stock-frozen'):
        ratios = [times[method][i] / times['stock'][i] for i in rounds]
        yield np.percentile(ratios, [25, 50, 75])


def draw(ax, series, title):
    for index, (label, values) in enumerate(series):
        for offset, color, quantiles in zip([-.20, 0, .20], ['#147d74', '#9a5831', '#6d5b9e'], values):
            q1, med, q3 = quantiles
            ax.errorbar(med, index + offset, xerr=[[med - q1], [q3 - med]], fmt='o', color=color, capsize=3)
    ax.set_yticks(range(len(series)), [label for label, _ in series])
    ax.invert_yaxis()
    ax.axvline(1, color='#555555', ls='--', lw=1)
    ax.set_xlabel('time / stock FLA time')
    ax.set_title(title)
    ax.grid(axis='x', color='#dddddd')
    ax.spines[['top', 'right']].set_visible(False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('gates', type=Path)
    p.add_argument('short_step', type=Path)
    p.add_argument('long_step', type=Path)
    p.add_argument('figure', type=Path)
    args = p.parse_args()
    gate_rows = read_csv(args.gates)
    ops = []
    for count in sorted({int(r['rows']) for r in gate_rows}):
        chosen = [r for r in gate_rows if int(r['rows']) == count and r['mode'] == 'forward+backward']
        ops.append((f'{count:,} rows', list(summarize(chosen, 'rep', 'method', 'us'))))
    steps = [(name, list(summarize(read_csv(path), 'round', 'mode', 'wall_ms')))
             for name, path in [('GSM8K', args.short_step), ('No Robots', args.long_step)]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={'width_ratios': [1.3, 1]})
    draw(axes[0], ops, 'Gated RMSNorm forward + backward')
    draw(axes[1], steps, 'Qwen3.5-0.8B step (diagnostic)')
    axes[1].set_xlim(.99, 1.01)
    axes[1].set_xticks([.99, .995, 1, 1.005, 1.01])
    handles = [plt.Line2D([], [], color=c, marker='o', linestyle='none', label=l) for l, c in
               [('TTIR autodiff', '#147d74'), ('Handwritten tile', '#9a5831'), ('FLA with scale gradient skipped', '#6d5b9e')]]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .12, 1, 1))
    fig.savefig(args.figure, dpi=170, bbox_inches='tight')
