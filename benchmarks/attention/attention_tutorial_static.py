"""Give the existing descriptor tutorial compile-time batch, head and sequence dimensions."""

import sys
from pathlib import Path

import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark"))
from _common import load_tutorial

tutorial = load_tutorial("06-fused-attention.py")._attn_fwd.fn


@triton.jit
def attention(SCALE, LSE, Q, K, V, O, B: tl.constexpr, H: tl.constexpr, N: tl.constexpr, D: tl.constexpr,
              STAGE: tl.constexpr, QUERY_BLOCK: tl.constexpr = None):
    tutorial(SCALE, LSE, B, H, Q, K, V, O, N, D, 64, 32, False, STAGE, False, False, QUERY_BLOCK=QUERY_BLOCK)
