"""Shared helpers for benchmarking TTIR pass placement around AD."""
from contextlib import contextmanager
import hashlib
import importlib
from unittest.mock import patch


PLACEMENTS = ("none", "pre", "post", "both")


@contextmanager
def pass_placement(placement):
    """Select a placement for public AD calls during a single benchmark run."""
    if placement not in PLACEMENTS:
        raise ValueError(f"Unknown benchmark placement {placement!r}")

    ad = importlib.import_module("triton.experimental.autodiff")
    original_key = ad._pipeline_cache_key

    def differentiate(primal, spec):
        if placement in ("pre", "both"):
            ad._optimize_ttir(primal)
        derivative = ad._run_enzyme(primal, spec)
        if placement in ("post", "both"):
            ad._optimize_ttir(derivative)
        return derivative

    def cache_key(spec):
        key, digest = original_key(spec)
        suffix = f":ttir-benchmark:{placement}"
        return key + suffix, hashlib.sha256((digest + suffix).encode()).hexdigest()

    with patch.object(ad, "_differentiate_ttir_module", differentiate), patch.object(ad, "_pipeline_cache_key", cache_key):
        yield
