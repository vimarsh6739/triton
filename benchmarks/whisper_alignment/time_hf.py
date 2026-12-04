"""Time the released Transformers word-timestamp pipeline and its NumPy DTW boundary."""

import argparse
import csv
import random
import time
from functools import partial
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch
import transformers
from numba import njit
from transformers import pipeline
from transformers.models.whisper import generation_whisper

from compact import hf_compact, walk


@njit
def numba_dtw(matrix):
    """Compile the released recurrence with an explicitly float32 distance table."""
    tokens, frames = matrix.shape
    distance = np.full((tokens + 1, frames + 1), np.inf, dtype=np.float32)
    trace = np.empty((tokens, frames), dtype=np.uint8)
    distance[0, 0] = 0.0
    for j in range(1, frames + 1):
        for i in range(1, tokens + 1):
            diagonal = distance[i - 1, j - 1]
            up = distance[i - 1, j]
            left = distance[i, j - 1]
            if diagonal < up and diagonal < left:
                prev, direction = diagonal, 0
            elif up < diagonal and up < left:
                prev, direction = up, 1
            else:
                prev, direction = left, 2
            distance[i, j] = matrix[i - 1, j - 1] + prev
            trace[i - 1, j - 1] = direction
    path = walk(trace)
    return path[0], path[1]


def check_semantics(methods):
    rng = np.random.default_rng(2)
    cases = [np.zeros((1, 1)), np.ones((1, 9)), np.ones((9, 1)), np.zeros((4, 7)), np.zeros((7, 4))]
    # Diagonal and up tie below left at the bottom-right cell. HF still chooses left.
    strict_tie = np.array([[0.0, 0.0], [1.0, 0.0]])
    np.testing.assert_array_equal(np.stack(methods["transformers"](strict_tie)), [[0, 1, 1], [0, 0, 1]])
    cases.append(strict_tie)
    # Rounding the local input before adding the predecessor changes the winning edge.
    rounding = np.array([[1., -1. - 2.**-28], [-1., 0.]])
    native = methods["transformers"]
    if np.array_equal(native(rounding), native(rounding.astype(np.float32).astype(np.float64))):
        raise AssertionError("precision fixture failed to distinguish premature float32 conversion")
    cases.append(rounding)
    # Storing each partial distance in float64 also changes which route wins.
    cases.append(np.array([[1., -2.**-28], [1., 0.]]))
    cases.extend(rng.integers(-2, 3, (7, 11)).astype(np.float64) for _ in range(32))
    cases.append(np.full((4, 5), np.nan))
    for matrix in cases:
        expected = np.stack(native(matrix))
        for method in methods.values():
            np.testing.assert_array_equal(np.stack(method(matrix)), expected)
    print(f"Verified {len(cases)} ties, boundaries and rounding cases.", flush=True)


def capture(asr, audio, methods):
    windows = []

    def save(matrix):
        result = methods["transformers"](matrix)
        windows.append((matrix.copy(), np.stack(result)))
        return result

    with patch.object(generation_whisper, "_dynamic_time_warping", save):
        expected = asr(str(audio), return_timestamps="word")
    if not windows or not expected["chunks"]:
        raise AssertionError(f"No word-timestamp alignment for {audio}")
    for matrix, path in windows:
        for method in methods.values():
            np.testing.assert_array_equal(np.stack(method(matrix)), path)
    return audio, windows, expected


def measure(asr, clip, method, scope):
    audio, windows, expected = clip
    if scope == "dtw":
        total_ns = 0
        for matrix, expected_path in windows:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            path = method(matrix)
            total_ns += time.perf_counter_ns() - start
            np.testing.assert_array_equal(np.stack(path), expected_path)
        return total_ns / 1e6
    with patch.object(generation_whisper, "_dynamic_time_warping", method):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        result = asr(str(audio), return_timestamps="word")
        torch.cuda.synchronize()
        ms = (time.perf_counter_ns() - start) / 1e6
    if result != expected:
        raise AssertionError(f"Returned text or timestamped chunks changed for {audio}")
    return ms


def main(argv=None, methods=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("--model", default="openai/whisper-tiny.en", help="model identifier or local model directory")
    parser.add_argument("--revision", default="87c7102498dcde7456f24cfd30239ca606ed9063")
    parser.add_argument("--full-rounds", type=int, default=16)
    parser.add_argument("--dtw-rounds", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.full_rounds, args.dtw_rounds) < 1 or len({p.name for p in args.audio}) != len(args.audio):
        parser.error("provide positive round counts and unique recording names")

    revision = None if Path(args.model).is_dir() else args.revision
    asr = pipeline("automatic-speech-recognition", model=args.model, revision=revision, device=0)
    dtype = next(asr.model.parameters()).dtype
    print(f"Transformers {transformers.__version__}, {dtype}, {torch.cuda.get_device_name()}", flush=True)
    stock = generation_whisper._dynamic_time_warping
    if methods is None:
        methods = {"transformers": stock, "numba": numba_dtw, "compact_ad": hf_compact,
               "compact_hand": partial(hf_compact, generated=False)}
    check_semantics(methods)
    clips = []
    for audio in args.audio:
        clip = capture(asr, audio, methods)
        clips.append(clip)
        print(f"{audio.name}: {len(clip[2]['chunks'])} words, {len(clip[1])} alignment windows verified", flush=True)

    rng = random.Random(27)
    names = list(methods)
    with args.output.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["scope", "round", "recording", "order", "words", "windows", *(f"{k}_ms" for k in names)])
        for scope, rounds in [("dtw", args.dtw_rounds), ("asr_pipeline", args.full_rounds)]:
            for clip in clips:
                for method in methods.values():
                    measure(asr, clip, method, scope)
            totals = {k: [] for k in names}
            for r in range(rounds):
                indices = list(range(len(clips)))
                rng.shuffle(indices)
                corpus = dict.fromkeys(names, 0.)
                for i in indices:
                    clip = clips[i]
                    shift = (i + r) % len(names)
                    order = names[shift:] + names[:shift]
                    if (r // len(names)) % 2:
                        order.reverse()
                    times = {k: measure(asr, clip, methods[k], scope) for k in order}
                    row = [scope, r, clip[0].name, ",".join(order), len(clip[2]["chunks"]), len(clip[1])]
                    writer.writerow([*row, *(times[k] for k in names)])
                    for key in names:
                        corpus[key] += times[key]
                for key in names:
                    totals[key].append(corpus[key])
                out.flush()
            print(scope, "median corpus ms", {k: round(median(v), 3) for k, v in totals.items()}, flush=True)


if __name__ == "__main__":
    main()
