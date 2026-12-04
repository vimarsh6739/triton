"""Collect paired complete-program timings from the raw CSVs in the study commits."""

import argparse
import csv
import io
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
NATIVE_WHISPER = "ee46ed401d0da88412b14c19afd1e684e68b6a2b"
HF_WHISPER = "b2cb1acc6e51861f9059d8ec14e3a43227172ce3"
MOVIELENS = "8e77c25e7b463df95b63adac465e852f5076d306"
LOL = "cebf54b39e082401087d8347f1e27817bf4737ed"
LOL_BATCHES = "b8d4c90f50b12608bfba8ecce89642621590f298"
FIVEK = "7a7f2b87f71c2f32212824adf884edcf838404e0"
HDRNET_CONTROLS = {"compiled": "compiled PyTorch", "cuda": "tuned CUDA"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE, text=True, encoding="utf-8")


def read_rows(commit, path):
    return list(csv.DictReader(io.StringIO(git("show", f"{commit}:{path}"))))


def milliseconds(raw, scale=1):
    value = float(raw) * scale
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Expected a finite positive duration, got {raw!r}")
    return value


def fit_trials(rows, keys, duration, scale=1):
    trials = defaultdict(dict)
    for row in rows:
        key = tuple(int(row[column]) for column in keys)
        method = row["method"]
        if method in trials[key]:
            raise ValueError(f"Duplicate timing for {method} in trial {key}")
        trials[key][method] = milliseconds(row[duration], scale)
    return trials


def whisper_trials(rows, scope, methods):
    # Each observation covers the full nine-file corpus. Pair the rounds, then sum the files.
    recordings = defaultdict(dict)
    for row in rows:
        if row["scope"] == scope:
            key, clip = (int(row["round"]),), row["recording"]
            if clip in recordings[key]:
                raise ValueError(f"Duplicate recording {clip!r} in round {key[0]}")
            recordings[key][clip] = row
    expected = set(next(iter(recordings.values()), {}))
    if len(expected) != 9 or any(set(files) != expected for files in recordings.values()):
        raise ValueError(f"Expected the same nine recordings in every {scope} round")
    return {
        key: {method: math.fsum(milliseconds(r[method + "_ms"]) for r in files.values()) for method in methods}
        for key, files in recordings.items()
    }


def comparisons(workload, trials, controls, ad):
    if not trials:
        raise ValueError(f"No timings for {workload}")
    for method, label in controls.items():
        for key, times in sorted(trials.items()):
            if ad not in times or method not in times:
                raise ValueError(f"Missing {method}/{ad} pair for {workload} in trial {key}")
            # MovieLens reuses round numbers for each seed. Keep both components in its trial ID.
            trial = key[0] if len(key) == 1 else key
            yield workload, label, trial, round(times[method], 6), round(times[ad], 6)


def collect(fivek, hf_whisper):
    bilateral = "benchmark/bilateral/training"
    batches = read_rows(LOL_BATCHES, f"{bilateral}/results/lol-batches/epochs.csv")
    for size in (4, 8):
        rows = (row for row in batches if int(row["batch_size"]) == size)
        trials = fit_trials(rows, ("round",), "total_s", 1000)
        yield from comparisons(f"HDRNet LoL epoch (B={size})", trials, HDRNET_CONTROLS, "ttir")
    rows = read_rows(LOL, f"{bilateral}/results/lol-epoch.csv")
    trials = fit_trials(rows, ("round",), "seconds", 1000)
    yield from comparisons("HDRNet LoL epoch (B=1)", trials, HDRNET_CONTROLS, "ttir")
    for size, label in ((832, "1.04 MP"), (1664, "4.15 MP")):
        rows = read_rows(fivek, f"{bilateral}/fivek/results/{size}/timings.csv")
        trials = fit_trials(rows, ("trial",), "training_and_eval_seconds", 1000)
        yield from comparisons(f"HDRNet FiveK {label} fit", trials, HDRNET_CONTROLS, "ttir")

    alignment = "benchmarks/whisper_alignment"
    for commit, filename, scope, workload, controls in (
        (NATIVE_WHISPER, "rtx5090-compact.csv", "transcribe_file", "Whisper transcription",
         {"whisper": "native Whisper CUDA", "compact_hand": "compact handwritten"}),
        (hf_whisper, "rtx5090-hf.csv", "asr_pipeline", "Transformers Whisper transcription",
         {"transformers": "stock Transformers", "numba": "Numba CPU", "compact_hand": "compact handwritten"}),
    ):
        rows = read_rows(commit, f"{alignment}/{filename}")
        trials = whisper_trials(rows, scope, [*controls, "compact_ad"])
        yield from comparisons(workload, trials, controls, "compact_ad")

    rows = read_rows(MOVIELENS, "benchmark/results/movielens-u1/full-fit.csv")
    trials = fit_trials(rows, ("seed", "round"), "ms")
    yield from comparisons("MovieLens eight-epoch fit", trials,
                           {"inductor": "compiled PyTorch", "hand_triton": "handwritten Triton"}, "ttir_ad")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fivek-ref", default=FIVEK, help="commit or ref containing both FiveK fits")
    parser.add_argument("--hf-whisper-ref", default=HF_WHISPER,
                        help="commit or ref containing the Transformers pipeline")
    parser.add_argument("--output", type=Path, default=HERE / "samples.csv")
    args = parser.parse_args()
    fivek, hf_whisper = (git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").strip()
                         for ref in (args.fivek_ref, args.hf_whisper_ref))
    print(f"FiveK {fivek}\nTransformers Whisper {hf_whisper}", file=sys.stderr)
    rows = list(collect(fivek, hf_whisper))
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("workload", "reference", "trial", "reference_ms", "ad_ms"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
