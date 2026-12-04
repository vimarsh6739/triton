# Focus a hologram at two distances

The forward kernel simulates light arriving from 6,400 phase shifters. Triton AD differentiates the two-target intensity loss and PyTorch Adam learns a single phase mask. A separate CPU renderer propagates the mask through 21 distances and ZXing checks the reconstructed QR code.

Run from this folder. Designing the mask needs CUDA PyTorch, Triton with reverse AD and its matching Enzyme-JAX extension. A CPU can replay the included mask.

```sh
python -m pip install numpy scipy Pillow qrcode zxing-cpp
python demo.py --mask example/phase.npy --output /tmp/hologram-replay
python demo.py --message "HELLO MODAL" --output /tmp/hologram-fit
```

The outputs include a focus-sweep GIF. [Triton loss](propagate.py) · [Physical holography reference](https://www.computationalimaging.org/wp-content/uploads/2020/08/NeuralHolography_SIGAsia2020.pdf#page=11) · [Original measurements, figures and ablations](https://github.com/vimarsh6739/triton/tree/d3bff09221c5e31b155bbc14c6b0cd827baaa7e0/benchmarks/hologram)
