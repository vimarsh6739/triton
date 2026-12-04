"""Compare complete Whisper transcriptions, word timestamps, and DTW from the same nine recordings."""

import argparse
import csv
import random
import time
from itertools import permutations
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch
import whisper
from whisper import timing

from check_whisper import word_times
from compact import compact
from time_word_timestamps import capture_windows, measure as measure_timestamps


def check_ties():
    """Compare both schedules with the pinned CUDA implementation on finite costs."""
    rng = np.random.default_rng(1234)
    cases = [np.zeros((1, 1)), np.zeros((4, 7)), np.zeros((7, 4)), np.zeros((8, 8)),
             np.ones((1, 81)), np.ones((17, 1)), np.zeros((32, 37)), np.zeros((33, 37))]
    cases.extend(rng.integers(-3, 3, (13, 47)) for _ in range(32))
    for tokens, frames in ((31, 550), (32, 550), (33, 550), (63, 170), (64, 700), (65, 50), (100, 1500)):
        cases.append(rng.normal(size=(tokens, frames)))
    for costs in cases:
        x = torch.as_tensor(costs, dtype=torch.float32, device="cuda")
        expected = timing.dtw_cuda(x)
        np.testing.assert_array_equal(compact(x), expected)
        np.testing.assert_array_equal(compact(x, generated=False), expected)
    print(f"Matched Whisper CUDA on {len(cases)} tie, singleton and shape checks.", flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--download-root")
    parser.add_argument("--full-rounds", default=12, type=int)
    parser.add_argument("--stage-rounds", default=30, type=int)
    parser.add_argument("--alignment-rounds", default=42, type=int)
    parser.add_argument("--check-ties", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.full_rounds, args.stage_rounds, args.alignment_rounds) < 1:
        parser.error("all round counts must be positive")
    if args.check_ties:
        check_ties()
    model = whisper.load_model(args.model, device="cuda", download_root=args.download_root)
    settings = dict(language="en", temperature=0.0, word_timestamps=True, verbose=None)
    methods = {"whisper": timing.dtw_cuda, "compact_ad": compact, "compact_hand": lambda x: compact(x, generated=False)}
    clips = {}
    for file in args.audio:
        if file.name in clips:
            parser.error("audio files must have distinct names")
        alignments = []

        def capture(x):
            path = timing.dtw_cuda(x)
            alignments.append((x.detach().clone(), path))
            return path

        with patch.object(timing, "dtw", capture):
            stock = model.transcribe(str(file), **settings)
        for costs, path in alignments:
            for dtw in methods.values():
                np.testing.assert_array_equal(dtw(costs), path)
        expected_words = word_times(stock)
        if not expected_words or not alignments:
            raise ValueError(f"No word alignment in {file}")
        clips[file.name] = dict(file=file, windows=capture_windows(model, file), alignments=alignments,
                                text=stock["text"], words=expected_words)
        print(f"{file.name}: {len(expected_words)} words, {len(alignments)} alignment windows verified", flush=True)

    def measure(scope, clip, dtw):
        if scope == "word_timestamps":
            return measure_timestamps(clip["windows"], dtw)
        if scope == "dtw":
            elapsed = 0
            for costs, expected in clip["alignments"]:
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                path = dtw(costs)
                torch.cuda.synchronize()
                elapsed += time.perf_counter_ns() - start
                np.testing.assert_array_equal(path, expected)
            return elapsed / 1e6
        with patch.object(timing, "dtw", dtw):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            result = model.transcribe(str(clip["file"]), **settings)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
        if result["text"] != clip["text"] or word_times(result) != clip["words"]:
            raise AssertionError(f"Transcript or word boundaries changed for {clip['file']}")
        return elapsed

    rng = random.Random(2)
    orderings = list(permutations(methods))
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["scope", "round", "recording", "order", "words", *(f"{key}_ms" for key in methods)])
        for scope, rounds in (("dtw", args.alignment_rounds), ("word_timestamps", args.stage_rounds),
                              ("transcribe_file", args.full_rounds)):
            for clip in clips.values():
                for dtw in methods.values():
                    measure(scope, clip, dtw)
            totals = {name: [] for name in methods}
            for r in range(rounds):
                shuffled = list(enumerate(clips))
                rng.shuffle(shuffled)
                batch = dict.fromkeys(methods, 0.0)
                for index, name in shuffled:
                    order = orderings[(r + index) % len(orderings)]
                    clip = clips[name]
                    samples = {key: measure(scope, clip, methods[key]) for key in order}
                    row = [scope, r, name, ",".join(order), len(clip["words"])]
                    writer.writerow([*row, *(samples[k] for k in methods)])
                    for key in methods:
                        batch[key] += samples[key]
                for key in methods:
                    totals[key].append(batch[key])
                f.flush()
            print(scope, "median corpus ms", {k: round(median(v), 3) for k, v in totals.items()}, flush=True)


if __name__ == "__main__":
    run()
