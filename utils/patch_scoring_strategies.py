# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "scikit-learn>=1.3",
# ]
# ///
"""Ablation suite of closed-form patch-scoring strategies for dense ViT feature grids.

Standalone companion to `INSID3/models/insid3.py`'s in-context segmentation
model: same vocabulary (`support_features`/`support_mask` = the annotated
reference crop, `bg_bank` = a pool of background patch features, `beta`/`k` =
background-suppression strength/neighborhood size) but every strategy here is
closed-form math -- no new neural networks anywhere in this file -- built for
comparing candidate foreground/background scoring rules against a 64x64
(4096-patch) DINOv3 feature grid before wiring the winner into the real
pipeline.

Five strategies (Strategy Pattern, see `ScoringStrategy` / `PatchSegmenter`):
  A. DualMahalanobisStrategy        -- dual diagonal-Gaussian log-likelihood ratio
  B. BBSFiltrationStrategy          -- raw cosine match + Best-Buddies (MNN) bg suppression
  C. AgglomerativeClusterMNNStrategy-- cluster-centroid match + MNN bg suppression
  D. HybridGlobalTBSStrategy        -- raw cosine match + global-anchor relevance-gated penalty
  E. HybridClusterTBSStrategy       -- cluster-centroid match + cluster-anchor relevance-gated penalty

Two backends, same closed-form math, auto-selected per call by input type:
  - NumPy (always available): used by the mock demo below and whenever
    `query_features` is a plain ndarray. Cosine similarity is chunked
    matmuls; top-k is argpartition, never a full O(n log n) sort.
  - Torch (optional -- only imported if installed): used whenever
    `query_features` is a `torch.Tensor`. Same formulas, but `torch.topk`
    replaces argpartition and everything can run on a CUDA device, since in
    the real pipeline (`insid3_new_strategies_visual.py`) the DINOv3
    features already live on GPU -- profiling that path found the
    chunked-cosine/top-k/MNN calls were the dominant per-tile cost on CPU
    (~50s of a ~67s/tile real run), the exact computation a GPU matmul does
    orders of magnitude faster. Only the average-linkage agglomerative
    clustering (strategies C/E; scipy's `linkage`/`fcluster` on cosine
    distance) has no GPU path here and still runs on CPU/NumPy in both
    backends -- after the `max_points` subsample below it's a few seconds
    regardless, not the bottleneck this split targets.

Run directly for a mock end-to-end demo (NumPy backend):
    uv run python patch_scoring_strategies.py --log
"""
from __future__ import annotations

import contextlib
import os
from abc import ABC, abstractmethod

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

try:
    import torch
except ImportError:  # optional GPU backend -- the NumPy path works without it
    torch = None


def _is_torch_tensor(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _maybe_autocast(enabled: bool, device: "torch.device | None" = None):
    """bf16 autocast for the torch backend's matmul-heavy ops, mirroring
    `INSID3.models.insid3.INSID3._downstream_amp()` exactly: a blanket context
    manager around a whole phase (not hand-split per op), trusting autocast's
    own op-classification -- matmul (cosine similarity) casts to bf16, but
    reductions/norms (L2 normalize, mean/var, topk) stay fp32 automatically.
    No-op (nullcontext) off CUDA or when disabled, so the CPU/NumPy path and
    a CPU torch.Tensor path are both unaffected.
    """
    if enabled and device is not None and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


class _IdentityCache:
    """One-entry memoization keyed by input object identity (`id()`), for
    quantities a strategy documents as "cached ONCE upfront" (cluster
    centroids, ref/cluster-vs-bg_bank similarity) but that were only ever
    cached *within* a single `compute_scores()` call -- a caller that invokes
    the SAME strategy instance many times with the SAME support/bg_bank
    objects (e.g. `insid3_new_strategies_visual.py` scoring 144 region tiles
    against one target-independent reference) silently recomputed them every
    call. Measured: clustering alone was 2.1s of a 2.4s `compute_scores()`
    call at production scale (n_support=3000 post-subsample, dim=1024) --
    repeated over 144 tiles that is ~5 minutes of pure waste.

    `id()`-keying is safe here specifically because every real caller keeps
    its support/bg tensors alive for the whole cache's lifetime (a
    module-level dict in insid3_new_strategies_visual.py; local variables in
    the mock demo below) -- id() reuse-after-free never occurs. A caller that
    passes a FRESH array every call (e.g. a hypothetical per-tile-varying
    support set) simply never hits the cache: id() changes, key mismatches,
    it recomputes -- so this changes performance only, never correctness.
    """

    def __init__(self) -> None:
        self._key = None
        self._value = None

    def get(self, key):
        return self._value if self._key == key else None

    def set(self, key, value) -> None:
        self._key = key
        self._value = value


# ────────────────────────── shared, memory-bounded primitives ──────────────────────────
# Every cross-set distance computation below (query<->support, query<->bg_bank,
# bg_bank<->query) is chunked along the FIRST argument's rows so the largest
# matrix ever materialized is [chunk_size, N_other] rather than the full
# [4096, N_bg_bank] (or worse, [N_bg_bank, 4096]) cross matrix at once.

DEFAULT_CHUNK_SIZE = 512
DEFAULT_EPS = 1e-6


def _l2_normalize(x: np.ndarray, eps: float) -> np.ndarray:
    """Row-wise L2 normalization with a floor on the norm to avoid div-by-zero."""
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray, eps: float = DEFAULT_EPS) -> np.ndarray:
    """Full [len(a), len(b)] cosine similarity matrix. Only used where both sides
    are already known to be small (e.g. a handful of cluster centroids), never
    on the 4096-query x N_bg_bank cross product -- use `chunked_cosine_similarity`
    or the helpers below for that."""
    a_n = _l2_normalize(np.atleast_2d(a), eps)
    b_n = _l2_normalize(np.atleast_2d(b), eps)
    return a_n @ b_n.T


def chunked_cosine_similarity(a: np.ndarray, b: np.ndarray, chunk_size: int, eps: float = DEFAULT_EPS):
    """Yields (start, end, sim_chunk) with sim_chunk = cosine_sim(a[start:end], b),
    so at most [chunk_size, len(b)] floats exist at once."""
    a_n = _l2_normalize(a, eps)
    b_n = _l2_normalize(b, eps)
    n = a_n.shape[0]
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        yield start, end, a_n[start:end] @ b_n.T


def max_similarity_to_bank(query_features: np.ndarray, bank: np.ndarray,
                            chunk_size: int, eps: float = DEFAULT_EPS) -> np.ndarray:
    """Per-query max cosine similarity to any row of `bank` (used for all the
    "positive part" computations: max sim to fg support patches / cluster centroids)."""
    n = query_features.shape[0]
    if bank.shape[0] == 0:
        return np.full(n, -1.0, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    for start, end, sim in chunked_cosine_similarity(query_features, bank, chunk_size, eps):
        out[start:end] = sim.max(axis=1)
    return out


def topk_similarities(query_features: np.ndarray, bank: np.ndarray, k: int,
                       chunk_size: int, eps: float = DEFAULT_EPS) -> tuple[np.ndarray, np.ndarray]:
    """Per-query top-k (descending) cosine similarities into `bank`.

    Returns (idx, sim), each [N_query, k_eff] with k_eff = min(k, len(bank)).
    Uses argpartition (O(n)) + a small sort of just the k survivors, never a
    full O(n log n) sort of the whole row.
    """
    n = query_features.shape[0]
    k_eff = max(1, min(k, bank.shape[0]))
    idx_out = np.empty((n, k_eff), dtype=np.int64)
    sim_out = np.empty((n, k_eff), dtype=np.float64)
    for start, end, sim in chunked_cosine_similarity(query_features, bank, chunk_size, eps):
        idx_part = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
        rows = np.arange(sim.shape[0])[:, None]
        vals_part = sim[rows, idx_part]
        order = np.argsort(-vals_part, axis=1)
        idx_out[start:end] = idx_part[rows, order]
        sim_out[start:end] = vals_part[rows, order]
    return idx_out, sim_out


def mutual_nearest_neighbor_penalty(query_features: np.ndarray, bg_bank: np.ndarray, k: int,
                                     beta: float, chunk_size: int, eps: float = DEFAULT_EPS) -> np.ndarray:
    """beta * mean_k( cos(p, m_i) * I_MNN(p, m_i) ) for every query patch p.

    I_MNN(p, m_i) = 1 iff m_i is among p's forward top-k bg-bank neighbors AND
    p is, symmetrically, among m_i's own top-k neighbors when m_i is searched
    back against the FULL query/target patch grid (not against bg_bank). Both
    directions are computed as chunked cosine similarities, so neither the
    [N_query, N_bg] nor the [N_bg, N_query] cross matrix is ever fully
    materialized -- the only extra memory is the gathered [N_query, k, k]
    neighbor-id tensor, which is small even for k in the tens.

    Shared by BBSFiltrationStrategy (B) and AgglomerativeClusterMNNStrategy (C).
    """
    if bg_bank.shape[0] == 0:
        return np.zeros(query_features.shape[0], dtype=np.float64)
    fwd_idx, fwd_sim = topk_similarities(query_features, bg_bank, k, chunk_size, eps)   # query -> bg_bank
    bwd_idx, _ = topk_similarities(bg_bank, query_features, k, chunk_size, eps)         # bg_bank -> query
    q_ids = np.arange(query_features.shape[0])[:, None, None]                           # [N_query,1,1]
    neighbor_sets = bwd_idx[fwd_idx]                                                    # [N_query,k_fwd,k_bwd]
    indicator = (neighbor_sets == q_ids).any(axis=2).astype(np.float64)                 # [N_query,k_fwd]
    gated = fwd_sim * indicator
    return beta * gated.mean(axis=1)


def agglomerative_cluster_centroids(support_features: np.ndarray, support_mask: np.ndarray,
                                     distance_threshold: float, max_points: int = 3000,
                                     seed: int = 0) -> np.ndarray:
    """Cluster ALL support patches (not just the masked ones) via cosine-linkage
    agglomerative clustering, then keep only clusters that intersect the mask
    ("valid" clusters) and return one centroid per valid cluster.

    Clustering the full support set (rather than only the masked subset) is
    the point of the "spatial-semantic intersection" strategies (C, E): it
    recovers the natural environmental clusters in the crop, and the mask
    only decides which of those clusters count as on-target. A centroid is
    therefore the mean over ALL members of its cluster, not just the masked
    ones. Shared by AgglomerativeClusterMNNStrategy (C) and
    HybridClusterTBSStrategy (E).

    Average-linkage agglomerative clustering (scipy `linkage`/`fcluster`) is
    O(n^2) in both time and memory: a single small annotated crop (a few hundred
    patches) is instant, but a multi-shot reference set (real pipelines can
    concatenate dozens of reference tiles into one support bank, tens of
    thousands of patches) makes a full pairwise distance matrix intractable
    (n=20k already took ~15s in testing; n=140k would need a ~150GB matrix).
    Above `max_points`, a mask-stratified random subsample stands in for the
    full set before clustering -- recovering M cluster centroids only needs
    enough points to see the cluster structure, not every patch.
    """
    mask_bool = np.asarray(support_mask).astype(bool).ravel()
    n = support_features.shape[0]
    if n == 0:
        raise ValueError("support_features must be non-empty")

    if n > max_points:
        rng = np.random.default_rng(seed)
        fg_idx, bg_idx = np.flatnonzero(mask_bool), np.flatnonzero(~mask_bool)
        keep_fg = min(fg_idx.size, max(1, round(max_points * fg_idx.size / n)))
        keep_bg = min(bg_idx.size, max_points - keep_fg)
        sel = np.concatenate([
            rng.choice(fg_idx, size=keep_fg, replace=False) if fg_idx.size else fg_idx,
            rng.choice(bg_idx, size=keep_bg, replace=False) if bg_idx.size else bg_idx,
        ])
        support_features = support_features[sel]
        mask_bool = mask_bool[sel]
        n = support_features.shape[0]

    if n == 1:
        labels = np.zeros(1, dtype=int)
    else:
        # Average-linkage on cosine distance via scipy's O(n^2) nn-chain `linkage`
        # (~2x faster than sklearn's AgglomerativeClustering, and scipy is already a
        # dependency) -- the same swap the contrastive/main path made in
        # utils.clustering.agglomerative_clustering. Produces the same partition as
        # AgglomerativeClustering(metric="cosine", linkage="average",
        # distance_threshold=...): condensed cosine distances -> UPGMA merge ->
        # flat cut at the cosine-distance threshold (fcluster criterion="distance").
        # Only the grouping matters downstream (centroids are per-cluster means), so
        # scipy's differing label *values* are irrelevant.
        cond = pdist(support_features, metric="cosine")
        # pdist emits nan for any zero-norm row and can round to tiny negatives;
        # clamp both so linkage stays finite (cosine distance lives in [0, 2]).
        np.nan_to_num(cond, copy=False, nan=0.0)
        np.clip(cond, 0.0, None, out=cond)
        Z = linkage(cond, method="average")
        labels = fcluster(Z, t=distance_threshold, criterion="distance") - 1

    masked_labels = labels[mask_bool]
    if masked_labels.size == 0:
        # No masked support patch intersects any cluster (e.g. empty mask) --
        # fall back to one global centroid so downstream strategies still get
        # a valid anchor instead of an empty centroid bank.
        return support_features.mean(axis=0, keepdims=True)
    valid = np.unique(masked_labels)
    return np.stack([support_features[labels == lbl].mean(axis=0) for lbl in valid])


# ─────────────────────── torch backend (GPU-accelerated primitives) ───────────────────────
# Mirrors every NumPy primitive above 1:1, same semantics, dispatched to whenever
# `query_features` is a torch.Tensor (see each Strategy's compute_scores below).
# torch.topk replaces the argpartition trick directly (native op, no manual sort);
# everything else is the same chunked-matmul shape as the NumPy versions.

if torch is not None:

    def _l2_normalize_t(x: "torch.Tensor", eps: float) -> "torch.Tensor":
        return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)

    def cosine_similarity_matrix_t(a: "torch.Tensor", b: "torch.Tensor",
                                    eps: float = DEFAULT_EPS) -> "torch.Tensor":
        a_n = _l2_normalize_t(torch.atleast_2d(a), eps)
        b_n = _l2_normalize_t(torch.atleast_2d(b), eps)
        return a_n @ b_n.T

    def chunked_cosine_similarity_t(a: "torch.Tensor", b: "torch.Tensor", chunk_size: int,
                                     eps: float = DEFAULT_EPS):
        a_n = _l2_normalize_t(a, eps)
        b_n = _l2_normalize_t(b, eps)
        n = a_n.shape[0]
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            yield start, end, a_n[start:end] @ b_n.T

    def max_similarity_to_bank_t(query_features: "torch.Tensor", bank: "torch.Tensor",
                                  chunk_size: int, eps: float = DEFAULT_EPS) -> "torch.Tensor":
        n = query_features.shape[0]
        if bank.shape[0] == 0:
            return torch.full((n,), -1.0, dtype=query_features.dtype, device=query_features.device)
        out = torch.empty(n, dtype=query_features.dtype, device=query_features.device)
        for start, end, sim in chunked_cosine_similarity_t(query_features, bank, chunk_size, eps):
            out[start:end] = sim.max(dim=1).values
        return out

    def topk_similarities_t(query_features: "torch.Tensor", bank: "torch.Tensor", k: int,
                             chunk_size: int, eps: float = DEFAULT_EPS):
        n = query_features.shape[0]
        k_eff = max(1, min(k, bank.shape[0]))
        idx_out = torch.empty((n, k_eff), dtype=torch.int64, device=query_features.device)
        sim_out = torch.empty((n, k_eff), dtype=query_features.dtype, device=query_features.device)
        for start, end, sim in chunked_cosine_similarity_t(query_features, bank, chunk_size, eps):
            vals, idx = torch.topk(sim, k_eff, dim=1, largest=True, sorted=True)
            idx_out[start:end] = idx
            sim_out[start:end] = vals
        return idx_out, sim_out

    def mutual_nearest_neighbor_penalty_t(query_features: "torch.Tensor", bg_bank: "torch.Tensor",
                                           k: int, beta: float, chunk_size: int,
                                           eps: float = DEFAULT_EPS) -> "torch.Tensor":
        """Torch mirror of `mutual_nearest_neighbor_penalty` -- see its docstring
        for the MNN cycle-consistency definition; identical here, just on GPU tensors."""
        if bg_bank.shape[0] == 0:
            return torch.zeros(query_features.shape[0], dtype=query_features.dtype,
                                device=query_features.device)
        fwd_idx, fwd_sim = topk_similarities_t(query_features, bg_bank, k, chunk_size, eps)
        bwd_idx, _ = topk_similarities_t(bg_bank, query_features, k, chunk_size, eps)
        q_ids = torch.arange(query_features.shape[0], device=query_features.device)[:, None, None]
        neighbor_sets = bwd_idx[fwd_idx]                                    # [N_query,k_fwd,k_bwd]
        indicator = (neighbor_sets == q_ids).any(dim=2).to(fwd_sim.dtype)   # [N_query,k_fwd]
        gated = fwd_sim * indicator
        return beta * gated.mean(dim=1)

    def agglomerative_cluster_centroids_t(support_features: "torch.Tensor", support_mask: "torch.Tensor",
                                           distance_threshold: float, max_points: int = 3000,
                                           seed: int = 0) -> "torch.Tensor":
        """Torch-tensor-in/torch-tensor-out wrapper around the NumPy
        `agglomerative_cluster_centroids` -- scipy's linkage has no GPU implementation,
        so clustering itself drops to CPU (a round trip on at most `max_points`
        rows, a few seconds regardless per that function's docstring); every
        other torch strategy computation, the actual hot path, stays on GPU.
        """
        device, dtype = support_features.device, support_features.dtype
        support_np = support_features.detach().cpu().numpy()
        mask_np = support_mask.detach().cpu().numpy()
        centroids_np = agglomerative_cluster_centroids(support_np, mask_np, distance_threshold,
                                                         max_points=max_points, seed=seed)
        return torch.as_tensor(centroids_np, device=device, dtype=dtype)


def _cached_centroids(cache: _IdentityCache, support_features, support_mask,
                       distance_threshold: float, is_torch: bool):
    """`agglomerative_cluster_centroids[_t]`, memoized in `cache` by input identity
    (see `_IdentityCache`) -- shared by Strategies C and E, both of which recompute
    the same target-independent clustering otherwise."""
    key = (id(support_features), id(support_mask), distance_threshold)
    cached = cache.get(key)
    if cached is not None:
        return cached
    if is_torch:
        centroids = agglomerative_cluster_centroids_t(support_features, support_mask, distance_threshold)
    else:
        centroids = agglomerative_cluster_centroids(support_features, support_mask, distance_threshold)
    cache.set(key, centroids)
    return centroids


# ────────────────────────────── Strategy Pattern ──────────────────────────────

def aggregate_shielded_penalty(gated, beta: float, penalty_power: float = 1.0,
                               reduce: str = "mean"):
    """Aggregate per-top-k gated background penalties into one penalty per query.

    ``gated`` is an ``(N_query, k)`` tensor/array of the ReLU-gated per-background
    contributions ``max(0, cos(p, m_i) - lambda * shield_i)`` (>= 0). Returns::

        beta * ( reduce_k(gated) )^penalty_power

    where ``reduce`` is ``"mean"`` (average over the k background matches) or
    ``"sum"``. ``penalty_power=1.0`` with the matching ``reduce`` reproduces the
    historical formula exactly, so it is a no-op default. Raising ``penalty_power``
    sharpens the penalty (suppresses weakly-shielded background more aggressively).
    Backend-preserving: torch in / torch out, NumPy in / NumPy out.
    """
    if _is_torch_tensor(gated):
        agg = gated.mean(dim=1) if reduce == "mean" else gated.sum(dim=1)
        return beta * agg.clamp_min(0.0).pow(penalty_power)
    agg = gated.mean(axis=1) if reduce == "mean" else gated.sum(axis=1)
    return beta * np.power(np.clip(agg, 0.0, None), penalty_power)


class ScoringStrategy(ABC):
    """Abstract base for a closed-form query-patch scoring rule.

    Concrete strategies receive the full high-dimensional feature spaces
    (query grid, annotated support crop + its foreground mask, and a
    background patch bank) plus two shared hyperparameters -- `beta` (penalty
    strength) and `k` (background neighborhood size) -- and return one score
    per query patch.
    """

    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, eps: float = DEFAULT_EPS,
                 amp_dtype: str = "none") -> None:
        self.chunk_size = chunk_size
        self.eps = eps
        # Same vocabulary as the production model's `amp_dtype` config field
        # ("none" | "bf16"). Only affects the torch/CUDA backend -- the NumPy
        # backend (mock demo, CPU) ignores it entirely.
        if amp_dtype not in ("none", "bf16"):
            raise ValueError(f"amp_dtype must be 'none' or 'bf16', got {amp_dtype!r}")
        self._use_bf16 = amp_dtype == "bf16"

    @abstractmethod
    def compute_scores(
        self,
        query_features: np.ndarray,
        support_features: np.ndarray,
        support_mask: np.ndarray,
        bg_bank: np.ndarray,
        beta: float,
        k: int,
        lam: float = 1.0,
        penalty_power: float = 1.0,
    ) -> np.ndarray:
        """Score every query patch.

        Args:
            query_features: [N_query, D] feature vectors of the tile to score
                (N_query = 4096 for a 64x64 patch grid).
            support_features: [N_support, D] feature vectors of the annotated
                reference crop (foreground AND surrounding context).
            support_mask: [N_support] boolean/0-1 array, True/1 where the
                support patch falls on the annotated target.
            bg_bank: [N_bg, D] feature vectors of a background patch pool
                (drawn from elsewhere in the tile/region, assumed off-target).
            beta: background-penalty strength.
            k: background neighborhood size (top-k retrieval width).
            lam: shield discount factor for the relevance-shielded background
                penalty (strategies D/E only). The shield is multiplied by lam
                inside the ReLU gate: ReLU(bg_sim - lam*shield). lam=1.0 is the
                original behavior; lam<1 forces background distractors to defend
                against a discounted shield, so they can no longer fully cancel
                their penalty. Ignored by strategies without a shield (A/B/C).

        Returns:
            [N_query] float64 scores, higher = more foreground-like.
        """
        raise NotImplementedError


class PatchSegmenter:
    """Context class: executes a `ScoringStrategy` over a tile and reshapes the
    flat per-patch scores back into the tile's spatial patch grid."""

    def __init__(self, strategy: ScoringStrategy) -> None:
        self.strategy = strategy

    def set_strategy(self, strategy: ScoringStrategy) -> None:
        self.strategy = strategy

    def run(
        self,
        query_features: np.ndarray,
        support_features: np.ndarray,
        support_mask: np.ndarray,
        bg_bank: np.ndarray,
        beta: float,
        k: int,
        grid_size: int = 64,
        lam: float = 1.0,
        penalty_power: float = 1.0,
    ) -> np.ndarray:
        """Run the active strategy and reshape its [N_query] scores to [grid_size, grid_size].

        Backend-preserving: a torch-tensor strategy result reshapes to a
        torch tensor (stays on its device), a NumPy result reshapes to ndarray.
        """
        scores = self.strategy.compute_scores(
            query_features, support_features, support_mask, bg_bank, beta, k, lam, penalty_power
        )
        expected = grid_size * grid_size
        if _is_torch_tensor(scores):
            scores = scores.reshape(-1)
            if scores.numel() != expected:
                raise ValueError(
                    f"strategy returned {scores.numel()} scores, expected {expected} "
                    f"for a {grid_size}x{grid_size} patch grid"
                )
            return scores.reshape(grid_size, grid_size)
        scores = np.asarray(scores, dtype=np.float64).ravel()
        if scores.size != expected:
            raise ValueError(
                f"strategy returned {scores.size} scores, expected {expected} "
                f"for a {grid_size}x{grid_size} patch grid"
            )
        return scores.reshape(grid_size, grid_size)


# ─────────────────────────────── Strategy A ───────────────────────────────

class DualMahalanobisStrategy(ScoringStrategy):
    """Dual-distributional diagonal-covariance Mahalanobis log-likelihood ratio.

    Models the foreground support patches and the background bank as two
    independent axis-aligned Gaussians and scores each query patch by how much
    more likely it is under the foreground Gaussian than under the background
    one -- the classic dual-Gaussian LLR, made robust with a diagonal
    (per-dimension) covariance instead of a full DxD one (cheap, and avoids a
    singular covariance when N_support/N_bg < D).
    """

    def compute_scores(self, query_features, support_features, support_mask, bg_bank, beta, k, lam=1.0, penalty_power=1.0):
        if _is_torch_tensor(query_features):
            with _maybe_autocast(self._use_bf16, query_features.device):
                mask_bool = support_mask.bool()
                fg_features = support_features[mask_bool]
                if fg_features.shape[0] == 0:
                    raise ValueError("support_mask selects zero foreground patches")
                if bg_bank.shape[0] == 0:
                    raise ValueError("bg_bank must be non-empty")

                mu_fg = fg_features.mean(dim=0)
                var_fg = fg_features.var(dim=0, unbiased=False) + self.eps
                d_fg = torch.sqrt(torch.sum((query_features - mu_fg) ** 2 / var_fg, dim=1))

                mu_bg = bg_bank.mean(dim=0)
                var_bg = bg_bank.var(dim=0, unbiased=False) + self.eps
                d_bg = torch.sqrt(torch.sum((query_features - mu_bg) ** 2 / var_bg, dim=1))
                # See the NumPy branch below for why this is additive, not subtractive.
                return -d_fg + beta * d_bg

        query_features = np.asarray(query_features, dtype=np.float64)
        support_features = np.asarray(support_features, dtype=np.float64)
        bg_bank = np.asarray(bg_bank, dtype=np.float64)
        mask_bool = np.asarray(support_mask).astype(bool).ravel()
        fg_features = support_features[mask_bool]
        if fg_features.shape[0] == 0:
            raise ValueError("support_mask selects zero foreground patches")
        if bg_bank.shape[0] == 0:
            raise ValueError("bg_bank must be non-empty")

        mu_fg = fg_features.mean(axis=0)
        var_fg = fg_features.var(axis=0) + self.eps  # epsilon regularizer: guards div-by-zero
        d_fg = np.sqrt(np.sum((query_features - mu_fg) ** 2 / var_fg, axis=1))

        mu_bg = bg_bank.mean(axis=0)
        var_bg = bg_bank.var(axis=0) + self.eps
        d_bg = np.sqrt(np.sum((query_features - mu_bg) ** 2 / var_bg, axis=1))

        positive_part = -d_fg
        # NOT a subtractive "positive - penalty" combination (unlike B/D/E below):
        # D_bg is LARGE when a query is FAR from the background distribution,
        # i.e. more foreground-like, so it must be ADDED, not subtracted.
        # score = -D_fg + beta*D_bg ~= 0.5*(D_bg^2 - D_fg^2) up to a constant,
        # the standard dual-Gaussian log-likelihood ratio. Subtracting
        # beta*D_bg instead would reward being close to BOTH distributions at
        # once, which is degenerate.
        bg_term = beta * d_bg
        return positive_part + bg_term


# ─────────────────────────────── Strategy B ───────────────────────────────

class BBSFiltrationStrategy(ScoringStrategy):
    """Raw multi-modal cosine matching with Best-Buddies (Mutual-Nearest-Neighbor)
    background suppression."""

    def compute_scores(self, query_features, support_features, support_mask, bg_bank, beta, k, lam=1.0, penalty_power=1.0):
        if _is_torch_tensor(query_features):
            with _maybe_autocast(self._use_bf16, query_features.device):
                mask_bool = support_mask.bool()
                fg_features = support_features[mask_bool]
                if fg_features.shape[0] == 0:
                    raise ValueError("support_mask selects zero foreground patches")
                positive_part = max_similarity_to_bank_t(query_features, fg_features, self.chunk_size, self.eps)
                penalty_part = mutual_nearest_neighbor_penalty_t(
                    query_features, bg_bank, k, beta, self.chunk_size, self.eps
                )
                return positive_part - penalty_part

        query_features = np.asarray(query_features, dtype=np.float64)
        support_features = np.asarray(support_features, dtype=np.float64)
        bg_bank = np.asarray(bg_bank, dtype=np.float64)
        mask_bool = np.asarray(support_mask).astype(bool).ravel()
        fg_features = support_features[mask_bool]
        if fg_features.shape[0] == 0:
            raise ValueError("support_mask selects zero foreground patches")

        positive_part = max_similarity_to_bank(query_features, fg_features, self.chunk_size, self.eps)
        penalty_part = mutual_nearest_neighbor_penalty(
            query_features, bg_bank, k, beta, self.chunk_size, self.eps
        )
        return positive_part - penalty_part


# ─────────────────────────────── Strategy C ───────────────────────────────

class AgglomerativeClusterMNNStrategy(ScoringStrategy):
    """Spatial-semantic intersection targeting: agglomerative-cluster centroid
    matching + the same MNN background penalty as Strategy B."""

    def __init__(self, cluster_distance_threshold: float = 0.3,
                 chunk_size: int = DEFAULT_CHUNK_SIZE, eps: float = DEFAULT_EPS,
                 amp_dtype: str = "none") -> None:
        super().__init__(chunk_size=chunk_size, eps=eps, amp_dtype=amp_dtype)
        self.cluster_distance_threshold = cluster_distance_threshold
        self._centroid_cache = _IdentityCache()

    def compute_scores(self, query_features, support_features, support_mask, bg_bank, beta, k, lam=1.0, penalty_power=1.0):
        if _is_torch_tensor(query_features):
            # Clustering itself is a CPU/scipy round trip (see the function's
            # docstring) -- kept outside autocast, same "clustering stays fp32"
            # principle the production model applies to its own clustering step.
            # Memoized (see _IdentityCache): a caller that reuses the same
            # target-independent support/mask objects across many tiles (the
            # real pipeline) skips re-clustering every single tile.
            centroids = _cached_centroids(
                self._centroid_cache, support_features, support_mask,
                self.cluster_distance_threshold, is_torch=True,
            )
            with _maybe_autocast(self._use_bf16, query_features.device):
                positive_part = max_similarity_to_bank_t(query_features, centroids, self.chunk_size, self.eps)
                penalty_part = mutual_nearest_neighbor_penalty_t(
                    query_features, bg_bank, k, beta, self.chunk_size, self.eps
                )
                return positive_part - penalty_part

        centroids = _cached_centroids(
            self._centroid_cache, support_features, support_mask,
            self.cluster_distance_threshold, is_torch=False,
        )
        query_features = np.asarray(query_features, dtype=np.float64)
        bg_bank = np.asarray(bg_bank, dtype=np.float64)
        positive_part = max_similarity_to_bank(query_features, centroids, self.chunk_size, self.eps)
        penalty_part = mutual_nearest_neighbor_penalty(
            query_features, bg_bank, k, beta, self.chunk_size, self.eps
        )
        return positive_part - penalty_part


# ─────────────────────────────── Strategy D ───────────────────────────────

class HybridGlobalTBSStrategy(ScoringStrategy):
    """Asymmetric Context-Target relevance-subtraction (TBS) with a single
    global anchor (the masked support centroid)."""

    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, eps: float = DEFAULT_EPS,
                 amp_dtype: str = "none") -> None:
        super().__init__(chunk_size=chunk_size, eps=eps, amp_dtype=amp_dtype)
        self._ref_bg_cache = _IdentityCache()

    def compute_scores(self, query_features, support_features, support_mask, bg_bank, beta, k, lam=1.0, penalty_power=1.0):
        if _is_torch_tensor(query_features):
            with _maybe_autocast(self._use_bf16, query_features.device):
                mask_bool = support_mask.bool()
                fg_features = support_features[mask_bool]
                if fg_features.shape[0] == 0:
                    raise ValueError("support_mask selects zero foreground patches")

                positive_part = max_similarity_to_bank_t(query_features, fg_features, self.chunk_size, self.eps)

                # Memoized (see _IdentityCache): independent of any query patch,
                # so a caller reusing the same support/bg_bank objects across
                # many tiles gets this computed once, not once per tile.
                cache_key = (id(support_features), id(support_mask), id(bg_bank))
                ref_bg_sim = self._ref_bg_cache.get(cache_key)
                if ref_bg_sim is None:
                    ref_mean = fg_features.mean(dim=0, keepdim=True)
                    ref_bg_sim = cosine_similarity_matrix_t(ref_mean, bg_bank, self.eps)[0]  # [N_bg]
                    self._ref_bg_cache.set(cache_key, ref_bg_sim)

                fwd_idx, fwd_sim = topk_similarities_t(query_features, bg_bank, k, self.chunk_size, self.eps)
                shield = ref_bg_sim[fwd_idx]
                gated = (fwd_sim - lam * shield).clamp_min(0.0)  # ReLU gate, (N, k)
                penalty_part = aggregate_shielded_penalty(gated, beta, penalty_power, reduce="mean")
                return positive_part - penalty_part

        cache_key = (id(support_features), id(support_mask), id(bg_bank))  # before any dtype-cast copy
        support_features_np = np.asarray(support_features, dtype=np.float64)
        bg_bank = np.asarray(bg_bank, dtype=np.float64)
        mask_bool = np.asarray(support_mask).astype(bool).ravel()
        fg_features = support_features_np[mask_bool]
        if fg_features.shape[0] == 0:
            raise ValueError("support_mask selects zero foreground patches")

        query_features = np.asarray(query_features, dtype=np.float64)
        positive_part = max_similarity_to_bank(query_features, fg_features, self.chunk_size, self.eps)

        ref_bg_sim = self._ref_bg_cache.get(cache_key)
        if ref_bg_sim is None:
            ref_mean = fg_features.mean(axis=0, keepdims=True)
            # Cached ONCE upfront (independent of any query patch): cos(ref_mean, bg_bank).
            # Reused for every query's top-k gather below instead of being
            # recomputed inside the per-patch loop.
            ref_bg_sim = cosine_similarity_matrix(ref_mean, bg_bank, self.eps)[0]  # [N_bg]
            self._ref_bg_cache.set(cache_key, ref_bg_sim)

        fwd_idx, fwd_sim = topk_similarities(query_features, bg_bank, k, self.chunk_size, self.eps)
        shield = ref_bg_sim[fwd_idx]  # O(1) gather, no recomputation
        gated = np.clip(fwd_sim - lam * shield, 0.0, None)  # ReLU gate, (N, k)
        penalty_part = aggregate_shielded_penalty(gated, beta, penalty_power, reduce="mean")  # beta * mean(.)^power
        return positive_part - penalty_part


# ─────────────────────────────── Strategy E ───────────────────────────────

def blended_positive_part(query_features, positive_part, ref_mean, alpha: float,
                          chunk_size: int, eps: float = DEFAULT_EPS):
    """positive_part_hybrid = positive_part^(1-alpha) * sim_global^alpha, a geometric-
    mean blend of the multi-modal per-cluster-centroid ``positive_part`` with
    ``sim_global`` -- each query patch's cosine similarity to the single GLOBAL
    foreground prototype ``ref_mean`` (the same anchor the penalty shield already
    uses, see ``HybridClusterTBSStrategy.compute_scores``). alpha=0 is a no-op
    (returns positive_part unchanged, sim_global not computed). Cosine similarities
    can be negative, where a fractional power is ill-defined, so both terms are
    clamped to >=0 before the blend (same ReLU convention ``aggregate_shielded_penalty``
    already uses) -- a patch that's anti-correlated with either anchor contributes 0,
    not a complex/NaN value. Backend-preserving: torch in / torch out, NumPy in /
    NumPy out. Returns (positive_part_hybrid, sim_global_or_None).
    """
    if alpha <= 0.0:
        return positive_part, None
    if _is_torch_tensor(query_features):
        sim_global = max_similarity_to_bank_t(query_features, ref_mean, chunk_size, eps)
        pos_nn = positive_part.clamp_min(0.0)
        sim_nn = sim_global.clamp_min(0.0)
        blended = pos_nn.pow(1.0 - alpha) * sim_nn.pow(alpha)
    else:
        sim_global = max_similarity_to_bank(query_features, ref_mean, chunk_size, eps)
        pos_nn = np.clip(positive_part, 0.0, None)
        sim_nn = np.clip(sim_global, 0.0, None)
        blended = np.power(pos_nn, 1.0 - alpha) * np.power(sim_nn, alpha)
    return blended, sim_global


class HybridClusterTBSStrategy(ScoringStrategy):
    """Asymmetric TBS with a multi-modal anchor: the same agglomerative-cluster
    centroids as Strategy C, used both as the positive-match bank and as a
    per-background-patch "target relevance shield"."""

    def __init__(self, cluster_distance_threshold: float = 0.3,
                 chunk_size: int = DEFAULT_CHUNK_SIZE, eps: float = DEFAULT_EPS,
                 amp_dtype: str = "none") -> None:
        super().__init__(chunk_size=chunk_size, eps=eps, amp_dtype=amp_dtype)
        self.cluster_distance_threshold = cluster_distance_threshold
        self._centroid_cache = _IdentityCache()
        self._shield_cache = _IdentityCache()
        self._ref_mean_cache = _IdentityCache()

    def compute_scores(self, query_features, support_features, support_mask, bg_bank, beta, k,
                       lam=1.0, penalty_power=1.0, hybrid_alpha: float = 0.0):
        if _is_torch_tensor(query_features):
            # See Strategy C: clustering stays outside autocast (CPU/scipy round
            # trip), memoized the same way -- shared cache instance methodology,
            # separate cache object per strategy instance.
            centroids = _cached_centroids(
                self._centroid_cache, support_features, support_mask,
                self.cluster_distance_threshold, is_torch=True,
            )
            with _maybe_autocast(self._use_bf16, query_features.device):
                positive_part = max_similarity_to_bank_t(query_features, centroids, self.chunk_size, self.eps)

                # Penalty shield uses a single GLOBAL ref anchor -- the mean of the
                # masked foreground support features -- rather than the multi-modal
                # per-cluster-centroid max. Memoized: depends only on the support
                # foreground + bg_bank, not the query.
                shield_key = (id(support_features), id(support_mask), id(bg_bank))
                shield_per_bg = self._shield_cache.get(shield_key)
                ref_mean = self._ref_mean_cache.get(shield_key)
                if shield_per_bg is None:
                    fg_features = support_features[support_mask.bool()]
                    if fg_features.shape[0] == 0:
                        raise ValueError("support_mask selects zero foreground patches")
                    ref_mean = fg_features.mean(dim=0, keepdim=True)
                    shield_per_bg = cosine_similarity_matrix_t(ref_mean, bg_bank, self.eps)[0]  # [N_bg]
                    self._shield_cache.set(shield_key, shield_per_bg)
                    self._ref_mean_cache.set(shield_key, ref_mean)

                positive_part, _sim_global = blended_positive_part(
                    query_features, positive_part, ref_mean, hybrid_alpha, self.chunk_size, self.eps)

                fwd_idx, fwd_sim = topk_similarities_t(query_features, bg_bank, k, self.chunk_size, self.eps)
                shield = shield_per_bg[fwd_idx]
                # Average penalty over the k background matches, then raised to
                # penalty_power: beta * mean_k( ReLU(.) )^penalty_power. penalty_power=1
                # reproduces the historical (beta / k) * sum(.) exactly (mean == sum / k).
                gated = (fwd_sim - lam * shield).clamp_min(0.0)
                penalty_part = aggregate_shielded_penalty(gated, beta, penalty_power, reduce="mean")
                return positive_part - penalty_part

        shield_key = (id(support_features), id(support_mask), id(bg_bank))  # before any dtype-cast copy
        centroids = _cached_centroids(
            self._centroid_cache, support_features, support_mask,
            self.cluster_distance_threshold, is_torch=False,
        )
        query_features = np.asarray(query_features, dtype=np.float64)
        support_features_np = np.asarray(support_features, dtype=np.float64)
        bg_bank = np.asarray(bg_bank, dtype=np.float64)
        positive_part = max_similarity_to_bank(query_features, centroids, self.chunk_size, self.eps)

        shield_per_bg = self._shield_cache.get(shield_key)
        ref_mean = self._ref_mean_cache.get(shield_key)
        if shield_per_bg is None:
            # Cached ONCE upfront (independent of any query patch): cos(ref_mean, bg_bank),
            # where ref_mean is the single GLOBAL mean of the masked foreground support
            # features -- not the multi-modal per-cluster-centroid max. Reused for every
            # query's top-k gather below.
            mask_bool = np.asarray(support_mask).astype(bool).ravel()
            fg_features = support_features_np[mask_bool]
            if fg_features.shape[0] == 0:
                raise ValueError("support_mask selects zero foreground patches")
            ref_mean = fg_features.mean(axis=0, keepdims=True)
            shield_per_bg = cosine_similarity_matrix(ref_mean, bg_bank, self.eps)[0]  # [N_bg]
            self._shield_cache.set(shield_key, shield_per_bg)
            self._ref_mean_cache.set(shield_key, ref_mean)

        positive_part, _sim_global = blended_positive_part(
            query_features, positive_part, ref_mean, hybrid_alpha, self.chunk_size, self.eps)

        fwd_idx, fwd_sim = topk_similarities(query_features, bg_bank, k, self.chunk_size, self.eps)
        shield = shield_per_bg[fwd_idx]
        # Average penalty over the k background matches, then raised to penalty_power:
        # beta * mean_k( ReLU(.) )^penalty_power. penalty_power=1 == (beta / k) * sum(.).
        gated = np.clip(fwd_sim - lam * shield, 0.0, None)
        penalty_part = aggregate_shielded_penalty(gated, beta, penalty_power, reduce="mean")
        return positive_part - penalty_part


# ─────────────────────────────────── Mock demo ───────────────────────────────────

def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def build_synthetic_scene(seed: int = 0, grid_size: int = 64, dim: int = 128,
                           noise_std: float = 0.5) -> dict:
    """Synthesize a plausible DINOv3-style feature scene for the mock demo:
    3 semantically distinct background modes (e.g. water/road/field) plus TWO
    related foreground sub-modes (e.g. sunlit vs. shadowed instances of the
    same target class), all as unit vectors in R^dim with Gaussian jitter.

    `noise_std` is a dimension-independent perturbation *budget* (the expected
    norm of the noise vector before renormalization) rather than a raw
    per-dimension sigma: in D dimensions an i.i.d. per-dimension sigma
    accumulates to a noise-vector norm of ~sigma*sqrt(D), which for D~100+
    swamps a unit center vector and makes every "mode" look like random noise
    once renormalized. Dividing by sqrt(dim) here keeps within-mode cosine
    coherence (and therefore agglomerative clustering) meaningful regardless
    of `dim`.

    Two foreground sub-modes (rather than one) are what let Strategies C/E's
    clustering step do something a single nearest-support-patch match (B/D)
    cannot: only clusters that intersect the mask are kept, and BOTH fg
    sub-mode clusters do, so their centroids jointly define the positive bank
    -- exercising the "spatial-semantic intersection" logic instead of
    degenerating to a per-patch lookup.

    - support_features/support_mask: a small annotated reference crop, split
      across both foreground sub-modes plus a slice of surrounding
      multi-modal background context.
    - bg_bank: a larger, purely-background pool spanning all 3 bg modes.
    - query_features: the grid_size x grid_size target grid -- multi-modal
      background everywhere, with one compact foreground blob (mixing both
      fg sub-modes) planted in the middle.
    """
    rng = np.random.default_rng(seed)
    fg_centers = [_unit(rng.normal(size=dim)) for _ in range(2)]
    bg_centers = [_unit(rng.normal(size=dim)) for _ in range(3)]
    per_dim_std = noise_std / np.sqrt(dim)

    def sample_around(center: np.ndarray, n: int) -> np.ndarray:
        pts = center[None, :] + rng.normal(0.0, per_dim_std, size=(n, dim))
        return _l2_normalize(pts, DEFAULT_EPS)

    # Annotated support crop: both fg sub-modes, plus a slice of surrounding bg context.
    n_support_fg_per_mode, n_support_bg_per_mode = 20, 26
    support_fg = np.concatenate([sample_around(c, n_support_fg_per_mode) for c in fg_centers])
    support_bg = np.concatenate([sample_around(c, n_support_bg_per_mode) for c in bg_centers])
    support_features = np.concatenate([support_fg, support_bg])
    support_mask = np.concatenate([
        np.ones(support_fg.shape[0], dtype=bool),
        np.zeros(support_bg.shape[0], dtype=bool),
    ])

    # Background bank: broad, multi-modal, purely off-target.
    n_bg_per_mode = 700
    bg_bank = np.concatenate([sample_around(c, n_bg_per_mode) for c in bg_centers])

    # Target grid: bg-mode assignment per patch, vectorized (no per-patch python loop).
    n_patches = grid_size * grid_size
    mode_assignment = rng.integers(0, len(bg_centers), size=n_patches)
    centers_arr = np.stack(bg_centers)
    query_features = centers_arr[mode_assignment] + rng.normal(0.0, per_dim_std, size=(n_patches, dim))
    query_features = _l2_normalize(query_features, DEFAULT_EPS)

    # Plant one compact foreground blob (mixing both fg sub-modes) near the grid center.
    blob = min(6, grid_size)
    r0 = grid_size // 2 - blob // 2
    c0 = grid_size // 2 - blob // 2
    rows, cols = np.meshgrid(np.arange(r0, r0 + blob), np.arange(c0, c0 + blob), indexing="ij")
    fg_patch_idx = (rows * grid_size + cols).ravel()
    fg_sub_assignment = rng.integers(0, len(fg_centers), size=fg_patch_idx.size)
    for sub_idx, center in enumerate(fg_centers):
        sel = fg_patch_idx[fg_sub_assignment == sub_idx]
        if sel.size:
            query_features[sel] = sample_around(center, sel.size)

    gt_mask = np.zeros(n_patches, dtype=bool)
    gt_mask[fg_patch_idx] = True

    return {
        "query_features": query_features,
        "support_features": support_features,
        "support_mask": support_mask,
        "bg_bank": bg_bank,
        "fg_center": fg_centers[0],
        "bg_centers": bg_centers,
        "gt_mask": gt_mask,
        "grid_size": grid_size,
    }


def build_strategies(amp_dtype: str = "none") -> dict[str, ScoringStrategy]:
    """One instance of each of the five ablation strategies, keyed by a stable
    slug used for both CLI output and saved-file names.

    `amp_dtype="bf16"` only affects torch/CUDA-tensor calls (see
    `ScoringStrategy.__init__`); the NumPy mock demo below ignores it.
    """
    return {
        "dual_mahalanobis": DualMahalanobisStrategy(amp_dtype=amp_dtype),
        "bbs_filtration": BBSFiltrationStrategy(amp_dtype=amp_dtype),
        "agglomerative_cluster_mnn": AgglomerativeClusterMNNStrategy(amp_dtype=amp_dtype),
        "hybrid_global_tbs": HybridGlobalTBSStrategy(amp_dtype=amp_dtype),
        "hybrid_cluster_tbs": HybridClusterTBSStrategy(amp_dtype=amp_dtype),
    }


def _run_sign_sanity_oracle(strategies: dict[str, ScoringStrategy], scene: dict,
                             beta: float, k: int) -> None:
    """score(query = mu_fg) must exceed score(query = mu_bg) for every strategy --
    a one-line probe that catches a flipped sign across the whole suite instead
    of relying on eyeballing a 64x64 heatmap."""
    probe = np.stack([scene["fg_center"], scene["bg_centers"][0]])
    for name, strategy in strategies.items():
        probe_scores = strategy.compute_scores(
            probe, scene["support_features"], scene["support_mask"], scene["bg_bank"], beta, k
        )
        assert probe_scores[0] > probe_scores[1], (
            f"{name}: sign-sanity oracle failed -- score(mu_fg)={probe_scores[0]:.4f} "
            f"<= score(mu_bg)={probe_scores[1]:.4f}"
        )
    print("[oracle] score(mu_fg) > score(mu_bg) holds for all 5 strategies.")


if __name__ == "__main__":
    import argparse
    import json
    import time

    parser = argparse.ArgumentParser(
        description="Mock run of all 5 patch-scoring strategies over a synthetic 64x64 tile."
    )
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="/tmp/ai-dino-data/insid3-graphs/scores")
    parser.add_argument("--log", action="store_true",
                         help="emit one JSONL summary record per strategy to stdout")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    scene = build_synthetic_scene(seed=args.seed, grid_size=args.grid_size, dim=args.dim)
    strategies = build_strategies()

    print(
        f"Synthetic scene: {scene['query_features'].shape[0]} query patches "
        f"({args.grid_size}x{args.grid_size}), dim={args.dim}, "
        f"{scene['support_features'].shape[0]} support patches "
        f"({int(scene['support_mask'].sum())} foreground), "
        f"{scene['bg_bank'].shape[0]} bg-bank patches."
    )

    _run_sign_sanity_oracle(strategies, scene, args.beta, args.k)

    segmenter = PatchSegmenter(strategy=next(iter(strategies.values())))
    gt = scene["gt_mask"]
    for name, strategy in strategies.items():
        segmenter.set_strategy(strategy)
        t0 = time.perf_counter()
        grid = segmenter.run(
            scene["query_features"], scene["support_features"], scene["support_mask"],
            scene["bg_bank"], args.beta, args.k, grid_size=args.grid_size,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        flat = grid.ravel()
        out_path = os.path.join(args.out_dir, f"{name}.npy")
        np.save(out_path, grid)

        # Informational only (real acceptance is the GMM visualization step):
        # how well the raw score separates the planted blob from everything else.
        record = {
            "strategy": name,
            "grid_size": args.grid_size,
            "elapsed_ms": round(elapsed_ms, 2),
            "score_min": float(flat.min()),
            "score_max": float(flat.max()),
            "score_mean": float(flat.mean()),
            "gt_fg_mean": float(flat[gt].mean()),
            "gt_bg_mean": float(flat[~gt].mean()),
            "gt_separation": float(flat[gt].mean() - flat[~gt].mean()),
            "argmax_rc": [int(x) for x in np.unravel_index(np.argmax(grid), grid.shape)],
            "out_path": out_path,
        }
        if args.log:
            print(json.dumps(record))
        else:
            print(
                f"{name:28s} min={record['score_min']:+.4f} max={record['score_max']:+.4f} "
                f"mean={record['score_mean']:+.4f} gt_sep={record['gt_separation']:+.4f} "
                f"({elapsed_ms:.1f} ms) -> {out_path}"
            )

    print(f"\nSaved 5 {args.grid_size}x{args.grid_size} score grids to {args.out_dir}")
