"""Portable weight-only NF4 storage. Each matmul reconstructs its own weight."""
import torch
from torch import nn
from torch.nn import functional as F

LEVELS = [-1, -.6961928, -.52507305, -.3949175, -.28444138, -.18477343,
          -.09105004, 0, .07958030, .16093020, .24611230, .33791524,
          .44070983, .56261700, .72295684, 1]


class PackedNF4Linear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
        self.register_buffer("levels", torch.tensor(LEVELS))
        midpoints = (self.levels[1:] + self.levels[:-1]) / 2
        codes, scales = [], []
        for block in linear.weight.detach().cpu().reshape(-1).split(1024 * 1024):
            weights = block.float().view(-1, 64)
            scale = weights.abs().amax(1, keepdim=True).clamp_min(1e-12)
            index = torch.bucketize(weights / scale, midpoints).to(torch.uint8).flatten()
            codes.append((index[::2] << 4) | index[1::2])
            scales.append(scale)
        self.register_buffer("codes", torch.cat(codes))
        self.register_buffer("scales", torch.cat(scales))

    def weight_for(self, dtype):
        indices = torch.stack((self.codes >> 4, self.codes & 15), dim=-1).reshape(-1, 64)
        values = self.levels[indices.long()] * self.scales
        return values.to(dtype).view(self.out_features, self.in_features)

    def forward(self, x):
        return F.linear(x, self.weight_for(x.dtype), self.bias)


@torch.no_grad()
def pack_decoder(model):
    for layer in model.model.language_model.layers:
        for parent in [layer.self_attn, layer.mlp]:
            for name, module in list(parent.named_children()):
                if isinstance(module, nn.Linear):
                    setattr(parent, name, PackedNF4Linear(module))
                elif hasattr(module, "base_layer") and isinstance(module.base_layer, nn.Linear):
                    # Preserve PEFT's trainable query/value branches.
                    module.base_layer = PackedNF4Linear(module.base_layer)
