"""Replay both released Whisper pipelines and compare paths, words and transcripts."""
import csv
from functools import partial
from pathlib import Path
from statistics import median

from transformers.models.whisper import generation_whisper
from whisper import timing

from alignment import alignment_path, diagonal
from compact import compact, hf_compact
import time_compact
import time_hf


def collect(case, path, corpus, names):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for workload, method in names.items():
        for scope in sorted({r["scope"] for r in rows}):
            values = [float(r[method + "_ms"]) for r in rows if r["scope"] == scope]
            case.record(f"{corpus} {workload}", scope, method, median(values) * 1000)


def compare(case):
    audio = str(case.assets["whisper_audio"])
    recording = Path(audio).stem.upper()
    stock = case.variant == "original"
    out = case.output / "openai.csv"
    methods = {"whisper": timing.dtw_cuda} if stock else {
        "compact_ad": partial(compact, ad_pipeline=case.pipeline),
        "full_path_ad": partial(alignment_path, step_vjp=case.autodiff(diagonal)),
    }
    time_compact.run([audio, "--download-root", str(case.assets["whisper_weights"]), "--full-rounds", "5",
                      "--stage-rounds", "7", "--alignment-rounds", "9", "--output", str(out)], methods=methods)
    names = {"compact": "whisper", "wavefront": "whisper"} if stock else {
        "compact": "compact_ad", "wavefront": "full_path_ad"}
    collect(case, out, f"OpenAI Whisper {recording}", names)

    out = case.output / "hf.csv"
    methods = {"transformers": generation_whisper._dynamic_time_warping}
    if not stock:
        methods["compact_ad"] = partial(hf_compact, ad_pipeline=case.pipeline)
    time_hf.main([audio, "--model", str(case.assets["whisper_hf_model"]), "--dtw-rounds", "9",
                  "--full-rounds", "5", "--output", str(out)], methods=methods)
    collect(case, out, f"Transformers Whisper {recording}", {"compact": "transformers" if stock else "compact_ad"})
