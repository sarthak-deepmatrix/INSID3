"""Clustering utilities."""

import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from utils.data import downsample_mask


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


def compute_ref_prototype(feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor) -> torch.Tensor:
    """Aggregate masked foreground patches into a single reference prototype.

    Per reference, average the debiased features under its (downsampled) foreground
    mask; average those per-reference means across references with equal weight, then
    L2-normalize. References whose mask is empty (negative examples) contribute nothing.

    This is the single source of truth for the reference prototype: ``predict_mask``,
    ``_build_reference_context``, and the merge of portable reference bundles all call
    it, so a merged bundle's prototype is bit-identical to a single combined run.

    Args:
        feat_refs_deb: (S, C, h, w) L2-normalized, positionally-debiased ref features.
        ref_masks: (S, 1, H, W) binary masks at image resolution.

    Returns:
        (C, 1) L2-normalized prototype.
    """
    S = feat_refs_deb.shape[0]
    _, _, h, w = feat_refs_deb.shape
    ref_prototypes = []
    for s in range(S):
        mask_s = downsample_mask(ref_masks[s:s + 1], h, w)
        fg = feat_refs_deb[s][:, mask_s]
        if fg.shape[1] > 0:
            ref_prototypes.append(fg.mean(dim=1))
    return F.normalize(
        torch.stack(ref_prototypes).mean(dim=0), p=2, dim=0
    ).unsqueeze(1)
