"""Transcribe the same recording with Whisper's CUDA backtrace and with TTIR AD."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import whisper
from whisper import timing
from whisper.audio import FRAMES_PER_SECOND, TOKENS_PER_SECOND

from alignment import alignment_path


def word_times(result):
    return [
        {key: word[key] for key in ("word", "start", "end")}
        for segment in result["segments"]
        for word in segment["words"]
    ]


def compare(model, audio, language, save_dir):
    expected = []
    alignments = []
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    def native(costs):
        path = timing.dtw_cuda(costs)
        expected.append((tuple(costs.shape), path))
        return path

    def generated(costs):
        index = len(alignments)
        shape, expected_path = expected[index]
        if tuple(costs.shape) != shape:
            raise AssertionError(f"Alignment {index} changed shape from {shape} to {tuple(costs.shape)}")
        path = alignment_path(costs)
        np.testing.assert_array_equal(path, expected_path, err_msg=f"Alignment {index}")
        alignments.append({"tokens": shape[0], "frames": shape[1], "path_cells": path.shape[1]})
        if save_dir is not None:
            np.save(save_dir / f"costs-{index}.npy", costs.detach().cpu().numpy())
            np.save(save_dir / f"path-{index}.npy", path)
        return path

    options = dict(word_timestamps=True, language=language, temperature=0.0, verbose=None)
    with patch.object(timing, "dtw", native):
        stock = model.transcribe(str(audio), **options)
    with patch.object(timing, "dtw", generated):
        result = model.transcribe(str(audio), **options)

    if not expected or len(expected) != len(alignments):
        raise AssertionError(f"Expected {len(expected)} alignments, compared {len(alignments)}")
    words = word_times(result)
    if result["text"] != stock["text"] or words != word_times(stock):
        raise AssertionError(f"Transcript or word boundaries differ\nWhisper: {word_times(stock)}\nTTIR AD: {words}")
    first_segment = next(segment for segment in result["segments"] if segment["words"])
    return {
        "alignments": alignments,
        "frames_per_second": TOKENS_PER_SECOND,
        "window_start_seconds": first_segment["seek"] / FRAMES_PER_SECOND,
        "words": words,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", default="tiny.en")
    parser.add_argument("--language", default="en")
    parser.add_argument("--download-root", help="Whisper model cache")
    parser.add_argument("--save-dir", type=Path, help="Write costs, generated paths and word times for plots and timing")
    args = parser.parse_args()

    model = whisper.load_model(args.model, device="cuda", download_root=args.download_root)
    report = compare(model, args.audio, args.language, args.save_dir)
    if args.save_dir is not None:
        output = {"audio": args.audio.name, "model": args.model, **report}
        (args.save_dir / "words.json").write_text(json.dumps(output, indent=2) + "\n")
    for i, alignment in enumerate(report["alignments"]):
        print("Window {}: {tokens} tokens × {frames} frames, all {path_cells} path cells match".format(i, **alignment))
    print(f"All {len(report['words'])} words match exactly in spelling, start and end time.")
    for word in report["words"]:
        print(f"{word['start']:6.2f}–{word['end']:.2f} s  {word['word'].strip()}")


if __name__ == "__main__":
    main()
