"""Check the first eight recordings in the pinned LibriSpeech sample with tiny.en."""

import argparse
import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import whisper

from check_whisper import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path, help="LibriSpeech validation Parquet file listed in the README")
    parser.add_argument("--download-root", help="Whisper model cache")
    parser.add_argument("--audio-dir", type=Path, help="Keep the eight FLAC recordings for timing")
    args = parser.parse_args()
    with duckdb.connect() as db:
        rows = db.execute(
            "SELECT id, audio.bytes FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number LIMIT 8",
            [str(args.shard)],
        ).fetchall()
    if [name for name, _ in rows] != [f"1272-128104-{n:04}" for n in range(8)]:
        raise ValueError("The shard does not contain the eight expected recordings")
    model = whisper.load_model("tiny.en", device="cuda", download_root=args.download_root)
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(("recording", "matching_words", "alignment_windows", "matching_path_cells"))
    with TemporaryDirectory() as directory:
        audio_dir = args.audio_dir or Path(directory)
        audio_dir.mkdir(parents=True, exist_ok=True)
        for name, audio in rows:
            clip = audio_dir / f"{name}.flac"
            clip.write_bytes(audio)
            result = compare(model, clip, "en", None)
            windows = result["alignments"]
            output.writerow((name, len(result["words"]), len(windows), sum(w["path_cells"] for w in windows)))


if __name__ == "__main__":
    main()
