# Find a spoken word with a Triton gradient

Kdenlive lets an editor select words in a transcript and insert that passage into the video timeline. Its native Whisper backend requests a start and end time for every word. This example runs that Whisper feature on CUDA. [Kdenlive manual](https://docs.kdenlive.org/en/effects_and_filters/speech_to_text.html#creating-clips-using-speech-recognition) · [Kdenlive's Whisper call](https://github.com/KDE/kdenlive/blob/73f290d57a9ec01d5b6513f644f631d9eac4923a/data/scripts/whisper/whispertotext.py#L69-L84)

## Hugging Face word timestamps

Transformers exposes this feature as `asr(audio, return_timestamps="word")`. The Insanely Fast Whisper CLI uses that call for its `--timestamp word` option. Replicate also exposes word timestamps in a hosted transcription API. The benchmark here runs the released Hugging Face pipeline locally with `openai/whisper-tiny.en`. [CLI call](https://github.com/Vaibhavs10/insanely-fast-whisper/blob/0fed9a41fe8a929698ee35aa2030793e649f21bc/src/insanely_fast_whisper/cli.py#L130-L165) · [Hosted API schema](https://replicate.com/vaibhavs10/incredibly-fast-whisper/api/schema)

**Review the tied comparison in `perturbed_min()`.** Transformers v5.24.1 chooses diagonal or up only for a unique lowest predecessor and otherwise chooses left. For local costs `[[0, 0], [1, 0]]`, the final predecessor costs are diagonal 0, up 0 and left 1. The released function chooses left. The generated pullback records that branch, including on ties where a mathematical derivative can be undefined. [Released DTW](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/whisper/generation_whisper.py#L65-L119) · [Triton helper](compact.py)

All four implementations receive the same NumPy float64 input. Transformers copies it from the GPU, and each compact GPU version includes the return transfer to CUDA and the transfer of its direction bytes back to the CPU. The CPU control uses Numba with an explicit float32 distance table and the same strict recurrence. Each method rounds after adding the float64 input cost to a predecessor. [Call site](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/whisper/generation_whisper.py#L339-L375) · [Timing and precision checks](time_hf.py)

| Median for nine recordings, RTX 5090, float32 tiny.en | Transformers 5.24.1 | CPU Numba | Compact TTIR AD | Compact handwritten |
| --- | ---: | ---: | ---: | ---: |
| DTW, CPU NumPy input to ordered CPU path | 116.555 ms | 1.586 ms | 2.111 ms | 2.121 ms |
| Complete ASR pipeline, FLAC filenames to timestamped words | 2,760.284 ms | 2,645.694 ms | 2,640.960 ms | 2,638.243 ms |

Compact AD cut full transcription time by **4.3%** against the release. It finished ahead in all 16 paired rounds and matched the text and every start and end for all 219 words. All arms also agreed on the 10 ordered paths and 41 tie, rounding and boundary fixtures. Compiling the strict loop on the CPU was faster for isolated DTW across the corpus. The three compiled alternatives had overlapping full-pipeline timings. On the longest recording, which spans two windows, the compact GPU aligned them in 0.910 ms and Numba took 0.968 ms. [Per-recording wall times](rtx5090-hf.csv)

We measured 40 DTW rounds and 16 complete transcription rounds. Each round sums the nine individual calls, shuffles file order and balances method order. The full measurement includes ffmpeg, feature extraction, autoregressive text generation, DTW and word grouping. We loaded and warmed the model before timing. A direct `njit` of the release's `float32_ones * np.inf` creates a float64 table in this environment and can change an alignment. The comparator explicitly requests float32 storage.

## Save the winning direction with a gradient

**Review `perturbed_min()` first.** Give the three routes into a cell the costs `diagonal`, `up + shift` and `left + 2 * shift`. At zero shift, the value is Whisper's usual minimum. Its derivative with respect to shift identifies the winning route with a 0, 1 or 2. For tied finite costs the generated pullback follows Whisper CUDA's diagonal, up, left priority. [Compact kernel](compact.py)

A single Triton block keeps the previous two anti-diagonals in registers and writes one direction byte per cell. A CPU walk follows those bytes to return Whisper's ordered token and frame indices. We differentiate the local Triton helper at TTIR before inlining it. The handwritten control uses the same GPU schedule, byte layout and CPU walk.

| Median time for all nine recordings, RTX 5090, tiny.en | Released Whisper | Compact TTIR AD | Compact handwritten |
| --- | ---: | ---: | ---: |
| DTW, resident GPU costs to CPU path | 4.152 ms | 1.171 ms | 1.172 ms |
| Word-timestamp stage, decoded windows to word boundaries | 78.269 ms | 75.356 ms | 75.332 ms |
| Complete `model.transcribe`, FLAC path to text and word boundaries | 1,236.827 ms | 1,233.432 ms | 1,236.396 ms |

The compact kernel matched all 10 paths and all 219 words, starts and ends. It also matched the CUDA reference on 47 tie, boundary and shape tests. The 3.55× DTW speedup saved time in every one of 42 paired word-timestamp rounds. The full transcription was faster in 9 of 18 rounds. File decoding and model work dominate this last measurement. [Timing script](time_compact.py) · [Per-recording samples](rtx5090-compact.csv)

Each round visited the same recordings in a shuffled order and balanced the order of the three implementations. We used four CPU threads and synchronized around warmed calls. Compilation and model loading happened before the timer. The full call includes ffmpeg, Mel features, transcription and word timestamps.

## Differentiate the entire path

Whisper scores a path through its token-by-audio-frame matrix by adding the costs of the visited cells. At each cell its Triton kernel takes the cheapest of three predecessors. It also compares those same predecessors to save which one won. A CPU loop follows those choices backwards. [Whisper kernel](https://github.com/openai/whisper/blob/31243bad24cc746f07d4c8bfdd2d974872cb1803/whisper/triton_ops.py#L27-L40) · [Whisper backtrace](https://github.com/openai/whisper/blob/31243bad24cc746f07d4c8bfdd2d974872cb1803/whisper/timing.py#L57-L79)

For a unique winning path, increasing one local cost by a sufficiently small amount raises the final score by that amount exactly when the path visited the cell. Its derivative is 1 on the path and 0 elsewhere. We write the minimum once, call `autodiff(diagonal)`, and seed the bottom-right distance with 1. With tied paths the gradient need not be unique. The generated reverse selects the same predecessor as Whisper CUDA on our tie fixtures. [Triton implementation](alignment.py) · [Prior work on the DTW gradient](https://proceedings.mlr.press/v70/cuturi17a/cuturi17a.pdf#page=3)

![Whisper token-by-frame scores and the path recovered from the gradient. The two occurrences of country begin at 6.02 and 10.22 seconds.](jfk-alignment.png)

Whisper's `tiny.en` model gave the two occurrences of “country” in its JFK recording different intervals, **6.02–6.36 s** and **10.22–10.50 s**. We transcribed the clip twice, passing the generated indices into Whisper's word-boundary code on the second run. All 572 ordered path cells and all 22 word ranges matched. The first eight recordings of a LibriSpeech validation sample, from one additional speaker, matched on 197 more words across nine windows. These checks use Whisper's CUDA implementation as the reference. [Word-boundary code](https://github.com/openai/whisper/blob/31243bad24cc746f07d4c8bfdd2d974872cb1803/whisper/timing.py#L214-L231) · [Per-recording results](librispeech.csv)

## What the schedule costs

| JFK alignment, RTX 5090 | Median | 10th–90th percentile |
| --- | ---: | ---: |
| Whisper CUDA and its CPU backtrace | 0.424 ms | 0.413–0.443 ms |
| Generated reverse, one GPU launch per sweep | 0.443 ms | 0.436–0.457 ms |
| Generated reverse, one launch per diagonal | 40.419 ms | 38.460–41.186 ms |

Each measurement starts with the same 23 × 550 GPU cost matrix and ends with the ordered path on the CPU. It includes allocation, transfer and path extraction. We warmed up each method three times, shuffled their order over 41 rounds and synchronized the GPU around each sample. Audio decoding, model inference and compilation are outside this timing. The two AD variants differentiate the same Triton function. [Benchmark](benchmark.py) · [Raw samples](rtx5090-jfk.json)

The current frontend cannot lower the three dynamic `memref.alloc` loop tapes from differentiating Whisper's unchanged kernel. This draft saves the forward distance table and schedules the generated derivative one diagonal at a time in reverse order. The faster schedule puts the loop on the GPU. It holds a float32 distance table, its adjoint, and the input-cost gradient.

The handwritten alignment is 69 source lines across `dtw_kernel`, `dtw_cuda` and `backtrace`. The demo's full alignment module is 92, including both schedules and the written MLIR loop. These counts include decorators and function docstrings and exclude imports, the module docstring, comments and blank lines. The demo removes the separate traceback rule. The schedule accounts for the extra code.

## Time to return word boundaries

| Complete word-timestamp stage, RTX 5090 with tiny.en | Whisper CUDA | TTIR AD |
| --- | ---: | ---: |
| JFK, 22 words | 7.856 ms | 7.886 ms |
| LibriSpeech 1272-128104-0001, 10 words | 7.511 ms | 7.448 ms |
| All nine recordings, 219 words | 78.366 ms | 78.848 ms |

These are medians of 60 paired rounds. For the nine-clip total we summed the timestamp calls in each round before taking the median. The generated path saved 0.063 ms on the 10-word recording. Across the full set it took 0.482 ms longer, about 0.6%.

We captured the actual inputs to `add_word_timestamps` during normal transcription and called it again with the same audio features and decoded tokens. Timing includes the model call that obtains cross-attention, alignment and word-boundary processing. Audio loading and transcript decoding happen before the timer. We warmed up both paths, alternated which method went first in a balanced random order, synchronized the GPU around each call, and compared every returned word, start and end. The run used four CPU threads. [Paired samples](rtx5090-word-timestamps.csv) · [Timing script](time_word_timestamps.py)

## Reproduce

Use a CUDA environment with the reverse-enabled Triton frontend at `d3004dd29a`, PyTorch, ffmpeg and the Enzyme-JAX extension built with Triton support. These commands run from this benchmark directory. [Measured Triton frontend](https://github.com/vimarsh6739/triton/tree/d3004dd29a69a38c5bbff0d4b351617788e8ad8d) · [Enzyme-JAX extension](https://github.com/vimarsh6739/Enzyme-JAX/pull/5)

```sh
git clone --depth 1 --branch v20250625 https://github.com/openai/whisper /tmp/whisper-reference
python -m pip install /tmp/whisper-reference matplotlib
python check_whisper.py /tmp/whisper-reference/tests/jfk.flac --save-dir /tmp/whisper-jfk
python plot_alignment.py /tmp/whisper-jfk jfk-alignment.png --highlight country
python benchmark.py /tmp/whisper-jfk/costs-0.npy --reference /tmp/whisper-jfk/path-0.npy \
  --include-python-sweep --check-ties --output timings.json
```

For the eight additional recordings, download the pinned shard and run the corpus check. It prints one CSV row per recording. [LibriSpeech sample](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/blob/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet)

```sh
curl -fL https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet -o /tmp/whisper-validation.parquet
python -m pip install duckdb
python check_librispeech.py /tmp/whisper-validation.parquet --audio-dir /tmp/whisper-librispeech
OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 python time_word_timestamps.py \
  /tmp/whisper-reference/tests/jfk.flac /tmp/whisper-librispeech/*.flac --output word-timestamps.csv
OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 python time_compact.py \
  /tmp/whisper-reference/tests/jfk.flac /tmp/whisper-librispeech/*.flac --check-ties \
  --full-rounds 18 --stage-rounds 42 --alignment-rounds 60 --output compact.csv
```

The Hugging Face driver uses the same FLAC files and a pinned Transformers checkpoint.

```sh
python -m pip install 'transformers==5.24.1' numba
OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 python time_hf.py \
  /tmp/whisper-reference/tests/jfk.flac /tmp/whisper-librispeech/*.flac --output hf.csv
```
