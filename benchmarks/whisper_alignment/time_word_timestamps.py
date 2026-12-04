"""Time Whisper's word-timestamp stage on the same decoded inputs with two DTW implementations."""

import argparse
import csv
import random
import time
from copy import deepcopy
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import whisper
from whisper import timing

from alignment import alignment_path
from check_whisper import word_times


def capture_windows(model, audio):
    windows = []

    def capture(**kwargs):
        # Whisper updates the segments in place. Keep their pre-alignment state for replay.
        inputs = dict(kwargs, segments=deepcopy(kwargs["segments"]), mel=kwargs["mel"].detach().clone())
        timing.add_word_timestamps(**kwargs)
        windows.append((inputs, word_times({"segments": kwargs["segments"]})))

    with patch("whisper.transcribe.add_word_timestamps", capture), patch.object(timing, "dtw", timing.dtw_cuda):
        model.transcribe(str(audio), language="en", temperature=0.0, word_timestamps=True, verbose=None)
    if not any(expected for _, expected in windows):
        raise ValueError(f"Whisper returned no words for {audio}")
    return windows


def measure(windows, dtw):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, nargs="+")
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--download-root", help="Whisper model cache")
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True, help="Write paired per-recording timings in ms")
    args = parser.parse_args()
    if args.rounds < 1 or len({p.name for p in args.audio}) != len(args.audio):
        parser.error("provide a positive round count and a distinct name for each recording")
    model = whisper.load_model(args.model, device="cuda", download_root=args.download_root)
    clips = {p.name: capture_windows(model, p) for p in args.audio}
    methods = {"whisper": timing.dtw_cuda, "ttir_ad": alignment_path}
    for windows in clips.values():
        for _ in range(3):
            for dtw in methods.values():
                measure(windows, dtw)

    rng = random.Random(1)
    # Balance which method goes first and shuffle the clip order in each round.
    reverse_order = [i % 2 for i in range(args.rounds)]
    rng.shuffle(reverse_order)
    names = list(clips)
    totals = {key: [] for key in methods}
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["round", "recording", "windows", "words", "first", "whisper_ms", "ttir_ad_ms"])
        for i, reverse in enumerate(reverse_order):
            order = list(reversed(methods)) if reverse else list(methods)
            batch = dict.fromkeys(methods, 0.0)
            rng.shuffle(names)
            for name in names:
                windows = clips[name]
                times = {key: measure(windows, methods[key]) for key in order}
                words = sum(len(expected) for _, expected in windows)
                writer.writerow([i, name, len(windows), words, order[0], times["whisper"], times["ttir_ad"]])
                for key in order:
                    batch[key] += times[key]
            for key in order:
                totals[key].append(batch[key])
    for key, samples in totals.items():
        print(f"{key}: {median(samples):.3f} ms median across {len(clips)} recordings")


if __name__ == "__main__":
    main()
