# Reverse-mode causal attention

The attention study checks output, dQ, dK and dV against FP64 PyTorch SDPA and
measures compiled causal attention against the Flash and math backends.
[Results and reproduction commands](results/attention-sm120/README.md)

The local descriptor tutorial includes an optional fixed query-block index used in the reverse schedule. Its forward-mode smoke test shares this copy of the tutorial with the reverse runs.
