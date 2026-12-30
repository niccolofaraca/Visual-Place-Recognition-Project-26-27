import torch
import torch.nn as nn

class NetVLAD(torch.nn.Module):
    def __init__(self, dim, alpha=100.0):
        super().__init__()
        self.dim = dim
        self.num_clusters = 64  # K
        self.alpha = alpha

        self.conv = nn.Conv2d(dim, self.num_clusters, (1, 1), bias=True)
        self.centroids = nn.Parameter(torch.randn(self.num_clusters, dim))

        self._init_weights()

    def init_centroids(self, descriptors: torch.Tensor):
        with torch.no_grad():
            self.centroids.copy_(descriptors.to(device=self.centroids.device, dtype=self.centroids.dtype))
            self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            self.conv.weight.copy_((2.0 * self.alpha * self.centroids).unsqueeze(-1).unsqueeze(-1))
            self.conv.bias.copy_(-self.alpha * self.centroids.norm(dim=1).pow(2))

    def forward(self, x):
        # x has shape [B, C, H, W], where C == self.dim and N = H * W descriptors
        batch_size, channels, height, width = x.shape
        num_descriptors = height * width

        # soft-assignment of features to the cluster
        logits = self.conv(x).view(batch_size, self.num_clusters, num_descriptors)
        soft_assign = torch.softmax(logits, dim=1)

        # flattening to [B, C, N] and computing residuals (xi - ck)
        x_flat = x.view(batch_size, channels, num_descriptors)
        centroids = self.centroids.to(dtype=x.dtype, device=x.device)
        # [B, 1, C, N] - [1, K, C, 1] -> [B, K, C, N]
        residuals = x_flat.unsqueeze(1) - centroids.view(1, self.num_clusters, channels, 1)

        # 3. Weighted sum of residuals over all N spatial locations -> [B, K, C]
        vlad = (soft_assign.unsqueeze(2) * residuals).sum(dim=-1)

        # 4. Intra-normalize per cluster (along D), flatten to [B, K*D], then L2-normalize
        vlad = torch.nn.functional.normalize(vlad, p=2, dim=-1, eps=1e-12)
        vlad = vlad.reshape(batch_size, -1)
        return torch.nn.functional.normalize(vlad, p=2, dim=1, eps=1e-12)