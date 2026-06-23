"""Clustering utilities."""

import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def agglomerative_clustering(X: torch.Tensor, tau: float) -> torch.Tensor:
    """Partition patches into clusters using cosine-distance agglomerative clustering.

    Average-linkage on cosine distance — the same partition the sklearn
    ``AgglomerativeClustering(metric='precomputed', linkage='average')`` produced, but via
    scipy's O(N^2) nn-chain ``linkage`` (~2x faster, and scipy is already a dependency).
    The cosine matrix is computed on-device; only the inherently sequential linkage step
    runs on CPU. Returns 0-based contiguous labels (callers use ``labels.max()+1`` as K
    and index directly by label).

    Args:
        X: (N, C) L2-normalized patch features.
        tau: similarity threshold (clusters are split below 1 - tau distance).

    Returns:
        (N,) integer cluster labels.
    """
    n = X.shape[0]
    if n <= 1:
        return torch.zeros(n, dtype=torch.long, device=X.device)
    S = (X @ X.T).clamp(-1, 1)
    D = (1.0 - S).cpu().numpy()
    cond = squareform(D, checks=False)                                  # condensed upper triangle
    Z = linkage(cond, method='average')                                # nn-chain, O(N^2)
    labels = fcluster(Z, t=float(1.0 - tau), criterion='distance') - 1  # 1..K -> 0..K-1
    return torch.from_numpy(labels).long().to(X.device)


def compute_cluster_prototypes(X: torch.Tensor, labels: torch.Tensor, K: int) -> torch.Tensor:
    """Compute an L2-normalized prototype for each cluster.

    Args:
        X: (N, C) patch features.
        labels: (N,) integer cluster assignments.
        K: number of clusters.

    Returns:
        (K, C) L2-normalized prototypes.
    """
    protos = []
    for k in range(K):
        idx = (labels == k)
        mu = X[idx].mean(dim=0) if idx.any() else torch.randn_like(X[0])
        protos.append(F.normalize(mu, p=2, dim=0).unsqueeze(0))
    return torch.cat(protos, dim=0)
