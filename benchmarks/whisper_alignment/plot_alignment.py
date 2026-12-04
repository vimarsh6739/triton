"""Draw the generated path and word times from a single Whisper alignment window."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D


def plot(directory, output, highlight):
    report = json.loads((directory / "words.json").read_text())
    if len(report["alignments"]) != 1:
        raise ValueError("This figure uses one alignment window. Choose a short recording.")
    costs = np.load(directory / "costs-0.npy")
    rows, frames = np.load(directory / "path-0.npy")
    rate = report["frames_per_second"]
    start = report["window_start_seconds"]
    word = highlight.casefold().strip() if highlight else None
    matches = [w for w in report["words"] if w["word"].strip(" .,!?").casefold() == word]
    if highlight and not matches:
        raise ValueError(f"{highlight!r} does not occur in the transcript")

    fig, (spans, grid) = plt.subplots(2, 1, sharex=True, figsize=(8.6, 4.8),
                                      gridspec_kw={"height_ratios": [1, 5]})
    fig.subplots_adjust(left=0.095, right=0.965, top=0.86, bottom=0.15, hspace=0.12)
    title = f"Where does Whisper hear “{highlight}”?" if highlight else "Where does each word fall in the recording?"
    fig.suptitle(title, x=0.095, y=0.97,
                 ha="left", weight="bold", fontsize=15)
    palette = LinearSegmentedColormap.from_list("attention", ["#f4f5ef", "#a5ccca", "#24616f"])
    score = -costs
    low, high = np.percentile(score, [2, 98])
    tokens, nframes = costs.shape
    grid.imshow(score, aspect="auto", interpolation="nearest", cmap=palette, vmin=low, vmax=high,
                extent=(start - 0.5 / rate, start + (nframes - 0.5) / rate, tokens - 0.5, -0.5))
    grid.plot(start + frames / rate, rows, color="white", lw=3, alpha=0.85)
    path_line, = grid.plot(start + frames / rate, rows, color="#a32d38", lw=1.45, label="Path from TTIR AD")
    strength = Line2D([], [], marker="s", linestyle="none", color="#377580", label="Stronger token–frame match")
    grid.legend(handles=[strength, path_line], loc="lower left", framealpha=0.96, fontsize=9)
    grid.set(xlabel="Time in recording (s)", ylabel="Token index", xlim=(start, start + nframes / rate))
    grid.spines[["top", "right"]].set_visible(False)
    spans.set_ylim(0, 1)
    spans.axis("off")
    for match in matches:
        a, b = match["start"], match["end"]
        grid.axvspan(a, b, color="#a32d38", alpha=0.07, linewidth=0)
        spans.plot([a, b], [0.06, 0.06], color="#a32d38", lw=4, solid_capstyle="butt")
        spans.text((a + b) / 2, 0.16, f"{match['word'].strip()}\n{a:.2f}–{b:.2f} s",
                   ha="center", va="bottom", fontsize=9)
    fig.savefig(output, dpi=170, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("save_dir", type=Path, help="Per-clip directory written by time_compact.py --save-alignments")
    parser.add_argument("output", type=Path)
    parser.add_argument("--highlight", help="Mark occurrences of a word above the path")
    args = parser.parse_args()
    plot(args.save_dir, args.output, args.highlight)
