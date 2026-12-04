"""Extract the four reference kernels from Google's pinned bilateral_slice.cu.cc."""
import argparse
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--as-published", action="store_true", help="retain the original guide-gradient boundary test")
    args = parser.parse_args()
    source = args.source.read_bytes()
    if hashlib.sha256(source).hexdigest() != "1e50b31aacfc2e2d95f4221d3cf21840547800bb3b1fa58eb2d49acf6e6e4c60":
        raise ValueError("Expected Google's e2f1833 release of bilateral_slice.cu.cc")
    # The original TensorFlow translation unit also contains launch wrappers
    # and a different bilateral operator. Only these ranges belong to slice-and-apply.
    lines = source.decode().splitlines(keepends=True)
    header = "".join(lines[:14] + lines[29:54] + lines[223:518])
    if not args.as_published:
        old = "__device__ float d_weight_z(float x) {\n  float abx = diff_abs(x);\n  if(abx > 1.0f) {"
        assert header.count(old) == 1
        header = header.replace(old, "__device__ float d_weight_z(double x) {\n  if (fabs(x) > sqrt(1.0 - 1e-8)) {")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "hdrnet_kernels.cuh").write_text(header)


if __name__ == "__main__":
    main()
