# Reverse-mode SAXPY

Run from this directory with a CUDA build of Triton AD. Each command checks the
output and the gradient with PyTorch and prints the generated derivative TTIR.

```sh
python saxpy.py > /tmp/saxpy.ttir
python saxpy.py --steps 3 > /tmp/saxpy_time.ttir
```

The first kernel stores `s = a*x + y`. A CUDA thread's element index corresponds
to one lane of the Triton block. Seed `ds` with an arbitrary output cotangent
and initialize `dy` to zero. The pullback adds the seed to `dy` and clears `ds`.

The second kernel applies the same update three times before the final SAXPY.
For `a = 2`, it stores `16*x + 15*y` and adds `15*ds` to `dy`. Look for the
`scf.for` that carries the cotangents in the generated TTIR. Since `a` is constant
for AD, the local derivative of each update is independent of the intermediate
`x`. This example needs no per-step tape or explicit checkpoint buffer.
