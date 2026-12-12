"""Fold a gauge vector d into a SwiGLU MLP: up rows *= d (and up bias), down columns /= d; gate untouched (I20)."""
import torch


def mlp_of(model, layer):
    return model.model.layers[layer].mlp


@torch.no_grad()
def fold_d(model, layer, d):
    mlp = mlp_of(model, layer)
    d = d.to(mlp.up_proj.weight.dtype).to(mlp.up_proj.weight.device)
    mlp.up_proj.weight.mul_(d[:, None])
    if getattr(mlp.up_proj, "bias", None) is not None:
        mlp.up_proj.bias.mul_(d)
    mlp.down_proj.weight.div_(d[None, :])
