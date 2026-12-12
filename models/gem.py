"""Generalized Mean (GeM) pooling layer for spatial feature maps."""

import torch


class GeM(torch.nn.Module):
    """Aggregate a (B, C, H, W) feature map via Generalized Mean pooling."""

    def __init__(self, p=3.0, eps=1e-6, flatten=True):
        super().__init__()
        self.p = torch.nn.Parameter(torch.ones(1) * p)
        self.eps = eps
        self.flatten = flatten

    def forward(self, features):
        p = self.p.float().clamp(min=self.eps)
        x = features.float().clamp(min=self.eps)
        pooled = x.pow(p).mean(dim=(-2, -1), keepdim=True).pow(1.0 / p)
        if self.flatten:
            return pooled.flatten(1)
        return pooled
