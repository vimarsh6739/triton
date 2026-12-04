"""Develop original FiveK RAWs and color-manage their matching Expert C renditions."""

import argparse
import csv
import hashlib
import subprocess
import tempfile
import urllib.request
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageOps
import rawpy
import tifffile


SOURCE = "https://data.csail.mit.edu/graphics/fivek/img"


def source_file(directory, name, collection, suffix, digest):
    path = directory / (name + suffix)
    def verify(candidate):
        with candidate.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected content in {path.name}")

    if path.is_file():
        verify(path)
    else:
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            candidate = Path(temp) / path.name
            urllib.request.urlretrieve(f"{SOURCE}/{collection}/{path.name}", candidate)
            verify(candidate)
            candidate.replace(path)
    return path


def rational_pair(tag):
    a, b, c, d = tag.value
    return Fraction(a, b), Fraction(c, d)


def develop(dng):
    with tifffile.TiffFile(dng) as file:
        main = file.pages[0]
        orientation = main.tags[274].value
        tags = main.pages[0].tags
        if rational_pair(tags[50718]) != (1, 1):
            raise ValueError(f"{dng} requires resampling the sensor lattice")
        left, top = rational_pair(tags[50719])
        width, height = rational_pair(tags[50720])
        if any(v.denominator != 1 for v in (left, top, width, height)):
            raise ValueError(f"Noninteger DNG default crop for {dng}")
        active_top, active_left, _, _ = tags[50829].value
    with rawpy.imread(str(dng)) as raw:
        left = int(left) + active_left - raw.sizes.left_margin
        top = int(top) + active_top - raw.sizes.top_margin
        rgb = raw.postprocess(demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD, use_camera_wb=True,
                              no_auto_bright=True, output_color=rawpy.ColorSpace.sRGB,
                              gamma=(2.4, 12.92), output_bps=8, user_flip=0)
    right, bottom = left + int(width), top + int(height)
    if left < 0 or top < 0 or right > rgb.shape[1] or bottom > rgb.shape[0]:
        raise ValueError(f"Default DNG crop lies outside the decoded frame of {dng}")
    photo = Image.fromarray(rgb[top:bottom, left:right])
    rotations = {1: None, 6: Image.Transpose.ROTATE_270, 8: Image.Transpose.ROTATE_90}
    rotate = rotations[orientation]
    return photo if rotate is None else photo.transpose(rotate)


def edge_alignment(photo, target):
    # Cross-correlate derivatives at thumbnail scale as an independent geometry check.
    def edges(frame):
        thumb = frame.convert("L")
        thumb.thumbnail((384, 384), Image.Resampling.BOX)
        return np.stack(np.gradient(np.asarray(thumb, dtype=np.float64)))

    a, b = edges(photo), edges(target)
    _, h, w = a.shape
    base = a[:, 2:-2, 2:-2].ravel()
    def score(dx, dy):
        shifted = b[:, 2 + dy:h - 2 + dy, 2 + dx:w - 2 + dx].ravel()
        return (base @ shifted) / (np.linalg.norm(base) * np.linalg.norm(shifted))
    return max((score(dx, dy), dx, dy) for dx in range(-2, 3) for dy in range(-2, 3))


def input_quality(photo, target):
    histogram = np.asarray(ImageChops.difference(photo, target).histogram()).reshape(3, 256)
    mse = (histogram * np.arange(256)**2).sum() / (3 * photo.width * photo.height * 255**2)
    return mse, -10 * np.log10(mse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("originals", type=Path, help="directory for original DNG and TIFF downloads")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.originals.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    checks, scores = [], []
    with Path(__file__).with_name("sources.csv").open() as manifest:
        for row in csv.DictReader(manifest):
            name = row["name"]
            dng = source_file(args.originals, name, "dng", ".dng", row["dng_sha256"])
            tiff = source_file(args.originals, name, "tiff16_c", ".tif", row["expert_c_sha256"])
            photo = develop(dng)
            with tifffile.TiffFile(tiff) as source:
                if source.pages[0].bitspersample != 16 or 34675 not in source.pages[0].tags:
                    raise ValueError(f"Expected a profiled 16-bit Expert C TIFF for {name}")
            with tempfile.TemporaryDirectory() as temp:
                srgb = Path(temp) / "target.tif"
                subprocess.run(["tificc", "-o*sRGB", "-t1", "-w8", str(tiff), str(srgb)],
                               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                with Image.open(srgb) as result:
                    target = result.convert("RGB")
            if photo.size != target.size or min(photo.size) < 1664:
                raise ValueError(f"Incompatible native geometry for {name}: {photo.size}, {target.size}")
            correlation, dx, dy = edge_alignment(photo, target)
            if (dx, dy) != (0, 0):
                raise ValueError(f"Image edges are displaced for {name}: {dx}, {dy}")
            checks.append((name, *photo.size, correlation, dx, dy))
            for short_edge in (832, 1664):
                long_edge = 3 * short_edge // 2
                shape = (long_edge, short_edge) if photo.width >= photo.height else (short_edge, long_edge)
                directory = args.output / str(short_edge) / row["split"]
                directory.mkdir(exist_ok=True, parents=True)
                rendered = [ImageOps.fit(frame, shape, method=Image.Resampling.BOX) for frame in (photo, target)]
                for key, image in zip(("input", "expert_c"), rendered):
                    image.save(directory / f"{name}_{key}.png", compress_level=1)
                scores.append((name, row["split"], short_edge, *input_quality(*rendered)))
            print(name, photo.size, f"edge correlation {correlation:.3f}", flush=True)
    with (args.output / "geometry.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("name", "width", "height", "edge_correlation", "dx", "dy"))
        writer.writerows(checks)
    with (args.output / "input_quality.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("name", "split", "short_edge", "source_mse", "source_psnr_db"))
        writer.writerows(scores)


if __name__ == "__main__":
    main()
