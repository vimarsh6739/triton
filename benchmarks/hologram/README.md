# A hologram with a hidden message

Move the simulated screen from 4 cm to 6 cm. The alien's message is a working QR code. The mask at left and the exposure stay fixed through the whole sweep.

![A fixed phase mask projects a pixel alien and then a QR code as the screen moves](example/focus-sweep.gif)

For one screen point the Triton kernel adds up the light waves from 6,400 phase shifters and compares the resulting brightness with the requested picture. Enzyme differentiates that kernel at TTIR. Adam uses the generated phase gradients to design one mask for both pictures. [Read the kernel](propagate.py)

## Try it

Replay the saved mask on a CPU from this directory. The script propagates the light afresh at each distance and runs ZXing on the reconstructed pixels.

```sh
python -m pip install numpy scipy Pillow qrcode zxing-cpp
python demo.py --mask example/phase.npy --output replay
```

To design another mask, use a CUDA environment with PyTorch, the reverse-mode Triton frontend on this branch, and an Enzyme-JAX build with the Triton derivative rules.

```sh
python demo.py --message "HELLO MODAL" --output my-hologram
```

The model assumes ideal square phase shifters illuminated by 532 nm light. The saved mask was optimized on an RTX 5090. The independent CPU renderer evaluates the Fresnel field on a finer grid. A hardware version would need a calibrated phase display. Peng et al. show a physical three-depth capture in Figure 9. [Neural Holography](https://www.computationalimaging.org/wp-content/uploads/2020/08/NeuralHolography_SIGAsia2020.pdf#page=11)
