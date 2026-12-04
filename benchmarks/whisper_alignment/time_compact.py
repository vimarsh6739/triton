"""Compare complete Whisper transcriptions, word timestamps, and DTW from the same nine recordings."""

import argparse
import csv
import json
from copy import deepcopy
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
from whisper.audio import FRAMES_PER_SECOND, TOKENS_PER_SECOND

from compact import compact


def word_times(result):
    return [
        {key: word[key] for key in ("word", "start", "end")}
        for segment in result["segments"]
        for word in segment["words"]
    ]


def measure_timestamps(windows, dtw):
    elapsed = 0
    with patch.object(timing, "dtw", dtw):
        for inputs, expected in windows:
            kwargs = dict(inputs, segments=deepcopy(inputs["segments"]))
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            timing.add_word_timestamps(**kwargs)
            torch.cuda.synchronize()
            elapsed += time.perf_counter_ns() - start
            if word_times({"segments": kwargs["segments"]}) != expected:
                raise AssertionError("Whisper word text or boundaries changed during replay")
    return elapsed / 1e6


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


def run(argv=None, methods=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--language", default="en")
    parser.add_argument("--download-root")
    parser.add_argument("--full-rounds", default=12, type=int)
    parser.add_argument("--stage-rounds", default=30, type=int)
    parser.add_argument("--alignment-rounds", default=42, type=int)
    parser.add_argument("--full-path", action="store_true", help="also time AD of the entire dynamic program")
    parser.add_argument("--save-alignments", type=Path, help="save verified paths and word times under each clip stem")
    parser.add_argument("--check-ties", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.full_rounds, args.stage_rounds, args.alignment_rounds) < 1:
        parser.error("all round counts must be positive")
    if args.save_alignments and len({file.stem for file in args.audio}) != len(args.audio):
        parser.error("audio files must have distinct stems when saving alignments")
    if args.check_ties:
        check_ties()
    model = whisper.load_model(args.model, device="cuda", download_root=args.download_root)
    settings = dict(language=args.language, temperature=0.0, word_timestamps=True, verbose=None)
    if methods is None:
        methods = {"whisper": timing.dtw_cuda, "compact_ad": compact, "compact_hand": lambda x: compact(x, generated=False)}
    if args.full_path:
        from alignment import alignment_path
        methods["full_path_ad"] = alignment_path
    clips = {}
    for file in args.audio:
        if file.name in clips:
            parser.error("audio files must have distinct names")
        alignments = []

        def capture(x):
            path = timing.dtw_cuda(x)
            alignments.append((x.detach().clone(), path))
            return path

        windows = []

        def capture_window(**kwargs):
            # Whisper mutates its segments during alignment. Save their input state for stage replay.
            inputs = dict(kwargs, segments=deepcopy(kwargs["segments"]), mel=kwargs["mel"].detach().clone())
            timing.add_word_timestamps(**kwargs)
            windows.append((inputs, word_times({"segments": kwargs["segments"]})))

        with patch.object(timing, "dtw", capture), patch("whisper.transcribe.add_word_timestamps", capture_window):
            stock = model.transcribe(str(file), **settings)
        for i, (costs, path) in enumerate(alignments):
            for name, dtw in methods.items():
                actual = dtw(costs)
                np.testing.assert_array_equal(actual, path)
                if args.save_alignments and name == "compact_ad":
                    directory = args.save_alignments / file.stem
                    directory.mkdir(parents=True, exist_ok=True)
                    np.save(directory / f"costs-{i}.npy", costs.cpu().numpy())
                    np.save(directory / f"path-{i}.npy", actual)
        expected_words = word_times(stock)
        if not expected_words or not alignments:
            raise ValueError(f"No word alignment in {file}")
        if args.save_alignments:
            directory = args.save_alignments / file.stem
            first = next(segment for segment in stock["segments"] if segment["words"])
            metadata = dict(audio=file.name, model=args.model, frames_per_second=TOKENS_PER_SECOND,
                            alignments=[dict(tokens=x.shape[0], frames=x.shape[1], path_cells=path.shape[1])
                                        for x, path in alignments],
                            window_start_seconds=first["seek"] / FRAMES_PER_SECOND, words=expected_words)
            (directory / "words.json").write_text(json.dumps(metadata, indent=2) + "\n")
        clips[file.name] = dict(file=file, windows=windows, alignments=alignments,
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
