import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Adapted from SALAD and OpenGlue
# https://github.com/serizba/salad/blob/main/models/aggregators/salad.py
# https://github.com/ucuapps/OpenGlue/blob/main/models/superglue/optimal_transport.py
def log_otp_solver(log_a, log_b, M, num_iters=20, reg=1.0) -> torch.Tensor:

        M = M / reg
        u, v = torch.zeros_like(log_a), torch.zeros_like(log_b)

        for _ in range(num_iters):
            u = log_a - torch.logsumexp(
                M + v.unsqueeze(1), dim=2
            )

            v = log_b - torch.logsumexp(
                M + u.unsqueeze(2), dim=1
            )

        return M + u.unsqueeze(2) + v.unsqueeze(1)

def get_matching_probs(S, dustbin_score=1.0, num_iters=3, reg=1.0):

    S = S.float()

    batch_size, m, n = S.size()

        # Add the dustbin row
    scores_with_dustbin = torch.empty(
        batch_size, m + 1, n,
        dtype=S.dtype,
        device=S.device
    )

    scores_with_dustbin[:, :m, :n] = S
    scores_with_dustbin[:, m, :] = dustbin_score

    # Define target marginal masses
    norm = -torch.tensor(math.log(n + m), device=S.device)

    log_a = norm.expand(m + 1).contiguous()
    log_b = norm.expand(n).contiguous()

    log_a[-1] = log_a[-1] + math.log(n - m)

    log_a = log_a.expand(batch_size, -1)
    log_b = log_b.expand(batch_size, -1)

    log_P = log_otp_solver(log_a,log_b,scores_with_dustbin,num_iters=num_iters,reg=reg)

    return log_P - norm


class SALAD(nn.Module):

    def __init__(
        self,
        in_channels: int = 256,
        num_clusters: int = 64,
        cluster_dim: int = 64,
        hidden_dim: int = 256,
        token_dim: int = 128,
        sinkhorn_iters: int = 3,
        dropout: float = 0.3
    ):
        super().__init__()
        if min(in_channels, num_clusters, cluster_dim, hidden_dim) <= 0:
            raise ValueError("Model dimensions must be positive")

        if token_dim < 0:
            raise ValueError("Token dimension cannot be negative")

        if sinkhorn_iters < 1:
            raise ValueError("Sinkhorn requires at least one iteration")

        self.in_channels = in_channels
        self.num_clusters = num_clusters
        self.cluster_dim = cluster_dim
        self.token_dim = token_dim
        self.sinkhorn_iters = sinkhorn_iters
        self.output_dim = num_clusters * cluster_dim + token_dim
        self.score_projection = nn.Sequential( # dove aggregare
            nn.Linear(in_channels, hidden_dim), 
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_clusters)
        )
        self.dustbin_score = nn.Parameter(torch.tensor(1.0))
        self.feature_projection = nn.Sequential( #cosa aggregare
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, cluster_dim)
        )
        if token_dim > 0:
            self.global_projection = nn.Sequential(
                nn.Linear(in_channels, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, token_dim)
            )
        else:
            self.global_projection = None



    
    '''def _sinkhorn(self, scores_with_dustbin: torch.Tensor) -> torch.Tensor:

        B, n, _ = scores_with_dustbin.shape
        m = self.num_clusters

        # Perform Sinkhorn in FP32 and log-space
        log_p = scores_with_dustbin.float()

        # Target column masses in log-space
        log_cluster_mass = log_p.new_zeros((1, 1, m + 1))
        log_cluster_mass[..., -1] = math.log(n - m)

        for _ in range(self.sinkhorn_iters):

            # Column normalization (cluster-to-feature)
            log_p = log_p - torch.logsumexp(
                log_p, dim=1, keepdim=True
            ) + log_cluster_mass

            # Row normalization (feature-to-cluster)
            log_p = log_p - torch.logsumexp(
                log_p, dim=2, keepdim=True
            )

        return log_p.exp()'''

    
    def forward(self, x):
        if x.ndim != 4:
            raise ValueError("Expected input shape (B, C, H, W)")
        
        B,C,H,W=x.shape
        n= H*W
        if C != self.in_channels:
            raise ValueError("Unexpected number of input channels")

        if n <= self.num_clusters:
            raise ValueError("Number of local features must exceed number of clusters")

        t = x.flatten(2).transpose(1, 2)
        f = self.feature_projection(t)
        scores = self.score_projection(t)
        # Match the original SALAD tensor layout
        scores = scores.transpose(1, 2)
        # Sinkhorn algorithm
        log_assignments = get_matching_probs(
            scores,
            self.dustbin_score,
            num_iters=self.sinkhorn_iters
        )
        assignments = log_assignments.exp()
        # Remove the dustbin
        assignments = assignments[:, :-1, :]
        # Restore our original tensor layout
        assignments = assignments.transpose(1, 2)
        v = torch.bmm(assignments.transpose(1, 2), f.float()) #batch matrix Multiplication
        if self.global_projection is not None:
            g = t.mean(dim=1)
            g = self.global_projection(g)
        else:
            g = None
        # Intra-normalization
        v = F.normalize(v.float(), p=2, dim=-1)

        # Global descriptor normalization
        if g is not None:
            g = F.normalize(g.float(), p=2, dim=-1)
        v = v.flatten(1)
        if g is not None: # concatenate 
            descriptor = torch.cat((g, v), dim=-1)
        else:
            descriptor = v
        descriptor = F.normalize(descriptor, p=2, dim=-1)
        return descriptor