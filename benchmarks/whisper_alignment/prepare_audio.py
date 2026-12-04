"""Extract the eight benchmark clips from the pinned LibriSpeech validation shard."""
import argparse
from pathlib import Path

import duckdb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with duckdb.connect() as db:
        rows = db.execute(
            "SELECT id, audio.bytes FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number LIMIT 8",
            [str(args.shard)],
        ).fetchall()
    if [name for name, _ in rows] != [f"1272-128104-{n:04}" for n in range(8)]:
        raise ValueError("The shard does not contain the eight expected recordings")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, audio in rows:
        (args.output / f"{name}.flac").write_bytes(audio)


if __name__ == "__main__":
    main()
