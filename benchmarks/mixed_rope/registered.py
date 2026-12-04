"""Expose the fixed-size RoPE-ViT patch rotation to Dynamo and AOTAutograd."""

import torch
from torch import Tensor

import kernels


@torch.library.custom_op("triton_ad_rope::rotate_patches", mutates_args=())
def rotate_patches(qkv: Tensor, freq: Tensor) -> Tensor:
    return kernels.forward(qkv, freq, 14)


@rotate_patches.register_fake
def _(qkv, freq):
    batch, tokens, _, heads, dim = qkv.shape
    return qkv.new_empty((2, batch, heads, tokens - 1, dim))


@torch.library.custom_op("triton_ad_rope::backward_patches", mutates_args=())
def backward_patches(qkv: Tensor, freq: Tensor, seed: Tensor) -> tuple[Tensor, Tensor]:
    return kernels.backward(qkv, freq, seed.contiguous(), 14, "ttir")


@backward_patches.register_fake
def _(qkv, freq, seed):
    return seed.new_empty(seed.shape), freq.new_empty(freq.shape)


def setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def backward(ctx, seed):
    qkv, freq = ctx.saved_tensors
    dqk, df = backward_patches(qkv, freq, seed)
    packed = torch.zeros_like(qkv)
    packed[:, 1:, :2] = dqk.permute(1, 3, 0, 2, 4)
    return packed, df


rotate_patches.register_autograd(backward, setup_context=setup_context)
