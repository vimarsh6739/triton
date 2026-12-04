# Train the learned 2D rotation in RoPE-ViT

[model_step.py](model_step.py) loads the authors’ ImageNet classifier, checkpoint and example image, then runs a supervised SGD step. All 176 parameter gradients and the logits are checked against the complex PyTorch rotation. [rotation.patch](rotation.patch) adds one way to replace the rotation in the upstream attention block. It also rejoins the class token and rotated patches with `torch.cat` so backward can use the original Q/K values. The comparison changes that hook and the phase calculation for the generated and handwritten VJPs. [Released model](https://github.com/naver-ai/rope-vit/blob/48d8df50250056a837672609bf764d80fb545869/models/vit_rope.py#L79-L103) · [Triton rotation and derivative](kernels.py)

Use CUDA PyTorch, a matching torchvision, timm, and Triton AD with its Enzyme-JAX extension. Run from this directory. The optional `--device cpu` model check compares the upstream complex and real PyTorch expressions.

```sh
git clone https://github.com/naver-ai/rope-vit /tmp/rope-vit
git -C /tmp/rope-vit checkout 48d8df50250056a837672609bf764d80fb545869
git -C /tmp/rope-vit apply "$PWD/rotation.patch"
curl -fL https://huggingface.co/naver-ai/rope_mixed_deit_small_patch16_LS/resolve/861edba1a542891456302b8f87afd4f289aa4abe/pytorch_model.bin -o /tmp/ropevit.bin
curl -fL https://raw.githubusercontent.com/pytorch/hub/c3beaae7d32fca2a23fec30aa7938ef5c9b6e5d5/images/dog.jpg -o /tmp/ropevit-dog.jpg
python model_step.py --upstream /tmp/rope-vit /tmp/ropevit.bin /tmp/ropevit-dog.jpg --output /tmp/mixed-rope --rounds 9
python benchmark.py --output /tmp/mixed-rope
python plot.py /tmp/mixed-rope
```

[Archived operator and classifier measurements](https://github.com/vimarsh6739/triton/tree/b6493689730d174614c16a14a6be97ede816466d/benchmarks/mixed_rope).
