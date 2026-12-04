# Word timestamps with Whisper

Run OpenAI Whisper's transcription or the Hugging Face ASR pipeline on the same recordings. Each runner substitutes only the dynamic time warping (DTW) operator. Triton AD differentiates the local minimum to find the chosen predecessor. The native audio loading, token generation and word grouping run unchanged. Each run checks the complete ordered path, transcript and word boundaries against its upstream backend. [OpenAI Whisper](https://github.com/openai/whisper/tree/v20250625) · [Transformers DTW](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/whisper/generation_whisper.py#L65-L119)

Use CUDA PyTorch, the Triton AD frontend and its compatible Enzyme-JAX compiler, ffmpeg, and the two pinned speech libraries. Run from this folder. The JFK recording alone suffices for a short run.

```sh
git clone --depth 1 --branch v20250625 https://github.com/openai/whisper /tmp/whisper-reference
python -m pip install /tmp/whisper-reference 'transformers==5.24.1' numba duckdb matplotlib
curl -fL https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet -o /tmp/whisper-validation.parquet
python prepare_audio.py /tmp/whisper-validation.parquet /tmp/whisper-clips
OMP_NUM_THREADS=4 python time_compact.py /tmp/whisper-reference/tests/jfk.flac /tmp/whisper-clips/*.flac --check-ties --save-alignments /tmp/alignments --output /tmp/openai-whisper.csv
OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 python time_hf.py /tmp/whisper-reference/tests/jfk.flac /tmp/whisper-clips/*.flac --output /tmp/hf-whisper.csv
python plot_alignment.py /tmp/alignments/jfk /tmp/jfk.png --highlight country
```

The compact AD and handwritten controls share one GPU schedule. HF also compares its original NumPy implementation and a Numba control with matching precision and tie handling. For the full-path derivative ablation add `--full-path` to the OpenAI command, or run `python benchmark.py /tmp/alignments/jfk/costs-0.npy --reference /tmp/alignments/jfk/path-0.npy --check-ties` on a saved alignment. [Kernel](compact.py) · [Original results and timing protocols](https://github.com/vimarsh6739/triton/tree/d3bff09221c5e31b155bbc14c6b0cd827baaa7e0/benchmarks/whisper_alignment)
