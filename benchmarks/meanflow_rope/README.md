# Q/K normalization and rotation in iMeanFlow

The training objective needs the directional derivative of its velocity predictor. Use [model.py](model.py) to run the authors' trained PyTorch inference port with its released rotary expression, a differentiable PyTorch rotation, and the [fused Triton JVP](kernels.py). A same-schedule hand JVP controls for implementation speed. The model-level checks evaluate three seeded latent/time directions and centered finite differences. [Original JAX training objective](https://github.com/Lyy-iiis/imeanflow/blob/bf60cd7cb653f6628e59d48034b333c5eba445e2/imf.py#L364-L384)

Use CUDA PyTorch, Triton AD and a matching Enzyme-JAX extension. [Four-scalar dtype-view reproducer](https://github.com/vimarsh6739/triton/blob/b6493689730d174614c16a14a6be97ede816466d/benchmarks/meanflow_rope/quarter_turn.py).

```sh
git clone --branch torch https://github.com/Lyy-iiis/imeanflow /tmp/imeanflow-torch
git -C /tmp/imeanflow-torch checkout 04687983e821b3ad01f54f03dc44194a33c20c54
curl -fL https://huggingface.co/Lyy0725/iMF/resolve/fbc11eb6687c5b6cff9beec1e6bb28fd2be46adb/iMF-B-2.pth -o /tmp/iMF-B-2.pth
echo '5923f151471ad7d6dbc41bd06ffd8fb9b65e438b0d078a594ff6a3de6971b5b2  /tmp/iMF-B-2.pth' | sha256sum -c -
cd benchmarks/meanflow_rope
python benchmark.py /tmp/meanflow-jvp
python model.py /tmp/imeanflow-torch /tmp/iMF-B-2.pth /tmp/meanflow-jvp --rounds 7
python compiled_model.py /tmp/imeanflow-torch /tmp/iMF-B-2.pth /tmp/meanflow-jvp --rounds 11
python plot.py /tmp/meanflow-jvp /tmp/meanflow-jvp/timing.png
```

[Archived run, timings and original report](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/meanflow_rope).
