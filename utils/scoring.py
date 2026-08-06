"""Patch scoring for the ``hybrid_cluster_tbs`` rule (docs/APPROACH.md §4).

Every target patch ``q_j`` gets one scalar score::

    S_j = positive_j - penalty_j

    positive_j = [max_c cos(q_j, mu_c)]^(1-alpha) * [cos(q_j, r_bar)]^alpha
    penalty_j  = beta * ( mean_{i in top-k} ReLU( cos(q_j, m_i)
                                                  - lambda * cos(r_bar, m_i) ) )^rho

where ``mu_c`` are agglomerative-cluster centroids of the reference support set,
``r_bar`` is the single mean foreground patch, and ``m_i`` are background-bank
patches. The ``lambda * cos(r_bar, m_i)`` term is the *shield*: a background
patch that already resembles the target class has its penalty contribution
discounted, so a neighbouring roof caught in the background rect cannot veto a
genuine detection. ``rho`` sharpens the result — weak, well-shielded penalties
are squashed toward zero while strong ones are amplified.

Both terms of the positive part are ReLU'd before exponentiation out of
necessity, not regularization: cosine similarities go negative and a fractional
power of a negative number is complex. A patch anti-correlated with either
anchor contributes 0, not NaN. At ``alpha=0`` the blend short-circuits to the
plain multi-modal max.

Torch-only. The reference-side quantities (centroids, ``r_bar``, and the
per-background shield) depend on the reference alone, never on the target, so
they are computed once into a :class:`ReferenceScoringContext` and reused across
every tile — the caller owns that lifetime explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

# Every cross-set similarity below is chunked along the first argument's rows, so
# the largest matrix materialized is [chunk, N_other] rather than the full
# [4096, N_bg] cross matrix.
DEFAULT_CHUNK_SIZE = 512
DEFAULT_EPS = 1e-6

# Above this many support patches, cluster a mask-stratified subsample instead of
# the full set: average-linkage is O(n^2) in time and memory, so a multi-tile
# reference bank (tens of thousands of patches) is otherwise intractable
# (n=20k took ~15s in testing; n=140k would need a ~150 GB matrix). Recovering M
# centroids only needs enough points to see the cluster structure.
CLUSTER_MAX_POINTS = 3000


def _l2_normalize(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def cosine_similarity_matrix(a: torch.Tensor, b: torch.Tensor,
                             eps: float = DEFAULT_EPS) -> torch.Tensor:
    return _l2_normalize(torch.atleast_2d(a), eps) @ _l2_normalize(torch.atleast_2d(b), eps).T


def chunked_cosine_similarity(a: torch.Tensor, b: torch.Tensor, chunk_size: int,
                              eps: float = DEFAULT_EPS, *,
                              a_normalized: bool = False, b_normalized: bool = False):
    """Yield ``(start, end, cos(a[start:end], b))`` in row-chunks of ``a``.

    ``a_normalized`` / ``b_normalized`` skip the corresponding L2 pass when the caller
    already holds unit rows. This is a real saving, not a micro-optimization: ``b`` is
    the background bank, so normalizing it here allocated a full ``(N_bg, C)`` fp32 copy
    — 1.4 GiB at N_bg = 350k — on EVERY call, to recompute a constant. ``bg_bank`` is
    normalized once in ``build_candidate_context`` precisely so this can be skipped.

    Only pass these when the rows really are unit: ``ctx.centroids`` (raw per-cluster
    means from ``agglomerative_cluster_centroids``) and ``ctx.ref_mean`` (a plain
    ``.mean()``) are NOT normalized, and skipping their pass would change the metric
    rather than just its cost.
    """
    a_n = a if a_normalized else _l2_normalize(a, eps)
    b_n = b if b_normalized else _l2_normalize(b, eps)
    for start in range(0, a_n.shape[0], chunk_size):
        end = min(start + chunk_size, a_n.shape[0])
        yield start, end, a_n[start:end] @ b_n.T


def max_similarity_to_bank(query: torch.Tensor, bank: torch.Tensor, chunk_size: int,
                           eps: float = DEFAULT_EPS, *,
                           query_normalized: bool = False,
                           bank_normalized: bool = False) -> torch.Tensor:
    n = query.shape[0]
    if bank.shape[0] == 0:
        return torch.full((n,), -1.0, dtype=query.dtype, device=query.device)
    out = torch.empty(n, dtype=query.dtype, device=query.device)
    for start, end, sim in chunked_cosine_similarity(
            query, bank, chunk_size, eps,
            a_normalized=query_normalized, b_normalized=bank_normalized):
        out[start:end] = sim.max(dim=1).values
    return out


def topk_similarities(query: torch.Tensor, bank: torch.Tensor, k: int, chunk_size: int,
                      eps: float = DEFAULT_EPS, *,
                      query_normalized: bool = False,
                      bank_normalized: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-``k`` cosine matches per query row. Indices are ORIGINAL ``bank`` row ids.

    Callers index shield/anchor vectors with the returned indices, so the identity of a
    bank row must survive the chunking — it does, because chunking is over ``query``
    rows only and every chunk scores the full bank.
    """
    n = query.shape[0]
    k_eff = max(1, min(k, bank.shape[0]))
    idx_out = torch.empty((n, k_eff), dtype=torch.int64, device=query.device)
    sim_out = torch.empty((n, k_eff), dtype=query.dtype, device=query.device)
    for start, end, sim in chunked_cosine_similarity(
            query, bank, chunk_size, eps,
            a_normalized=query_normalized, b_normalized=bank_normalized):
        vals, idx = torch.topk(sim, k_eff, dim=1, largest=True, sorted=True)
        idx_out[start:end] = idx
        sim_out[start:end] = vals
    return idx_out, sim_out


def aggregate_shielded_penalty(gated: torch.Tensor, beta: float,
                               penalty_power: float = 1.0) -> torch.Tensor:
    """``beta * mean_k(gated)^penalty_power``.

    ``gated`` is (N_query, k) of the ReLU-gated per-background contributions
    ``max(0, cos(q, m_i) - lambda * shield_i)``. Averaging (rather than summing)
    over the k matches makes the penalty invariant to ``bg_top_k``.
    ``penalty_power=1.0`` reproduces the historical ``(beta / k) * sum(.)``.

    Shared by the candidate scorer here and
    :func:`INSID3.utils.seeds.semantic_cluster_scores` — one equation, two call sites.
    """
    return beta * gated.mean(dim=1).clamp_min(0.0).pow(penalty_power)


def blended_positive_part(query: torch.Tensor, positive_part: torch.Tensor,
                          ref_mean: torch.Tensor, alpha: float, chunk_size: int,
                          eps: float = DEFAULT_EPS, *,
                          query_normalized: bool = False) -> torch.Tensor:
    """Geometric-mean blend ``positive^(1-alpha) * sim_global^alpha``.

    ``sim_global`` is each query's cosine similarity to ``ref_mean``, the SAME
    single global anchor the penalty shield uses — not a second, independent
    prototype. ``alpha <= 0`` is a no-op. See the module docstring for why both
    terms are clamped to >= 0 first.
    """
    if alpha <= 0.0:
        return positive_part
    sim_global = max_similarity_to_bank(query, ref_mean, chunk_size, eps,
                                        query_normalized=query_normalized)
    return positive_part.clamp_min(0.0).pow(1.0 - alpha) * sim_global.clamp_min(0.0).pow(alpha)


def agglomerative_cluster_centroids(support_features: torch.Tensor, support_mask: torch.Tensor,
                                    distance_threshold: float,
                                    max_points: int = CLUSTER_MAX_POINTS,
                                    seed: int = 0) -> torch.Tensor:
    """One centroid per support cluster that intersects the mask.

    Clusters ALL support patches, not just the masked ones — that is the point of
    the spatial-semantic intersection: clustering recovers the natural
    environmental groupings in the reference crop, and the mask only decides
    which of those count as on-target. A centroid is therefore the mean over ALL
    members of its cluster.

    scipy's ``linkage``/``fcluster`` have no GPU implementation, so this drops to
    CPU for a round trip over at most ``max_points`` rows (a few seconds
    regardless); every other computation in this module stays on GPU. Equivalent
    to ``AgglomerativeClustering(metric="cosine", linkage="average")`` — only the
    grouping matters, since centroids are per-cluster means.
    """
    device, dtype = support_features.device, support_features.dtype
    feats = support_features.detach().cpu().numpy()
    mask_bool = support_mask.detach().cpu().numpy().astype(bool).ravel()
    n = feats.shape[0]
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
        feats, mask_bool = feats[sel], mask_bool[sel]
        n = feats.shape[0]

    if n == 1:
        labels = np.zeros(1, dtype=int)
    else:
        cond = pdist(feats, metric="cosine")
        # pdist emits nan for any zero-norm row and can round to tiny negatives;
        # clamp both so linkage stays finite (cosine distance lives in [0, 2]).
        np.nan_to_num(cond, copy=False, nan=0.0)
        np.clip(cond, 0.0, None, out=cond)
        labels = fcluster(linkage(cond, method="average"), t=distance_threshold,
                          criterion="distance") - 1

    masked_labels = labels[mask_bool]
    if masked_labels.size == 0:
        # No masked support patch intersects any cluster (e.g. an empty mask) --
        # fall back to one global centroid so the caller still gets a valid anchor.
        centroids = feats.mean(axis=0, keepdims=True)
    else:
        centroids = np.stack([feats[labels == lbl].mean(axis=0)
                              for lbl in np.unique(masked_labels)])
    return torch.as_tensor(centroids, device=device, dtype=dtype)


@dataclass(frozen=True)
class ReferenceScoringContext:
    """Target-independent scoring inputs, built once per reference set.

    These depend only on the reference features and masks, so they are computed
    up front in :func:`build_reference_scoring_context` and reused for every
    target tile. (This replaces an ``id()``-keyed memoization cache: making the
    reuse explicit removes the need to reason about object lifetimes.)
    """

    centroids: torch.Tensor       # (M, C) multi-modal positive anchors mu_c
    ref_mean: torch.Tensor        # (1, C) single global foreground anchor r_bar
    bg_bank: torch.Tensor         # (N_bg, C) background patches m_i
    shield_per_bg: torch.Tensor   # (N_bg,) cos(r_bar, m_i)


def build_reference_scoring_context(support_features: torch.Tensor, support_mask: torch.Tensor,
                                    bg_bank: torch.Tensor, cluster_distance_threshold: float,
                                    eps: float = DEFAULT_EPS) -> ReferenceScoringContext:
    """Precompute the reference side of the score (centroids, anchor, shield)."""
    centroids = agglomerative_cluster_centroids(
        support_features, support_mask, cluster_distance_threshold)
    fg_features = support_features[support_mask.bool()]
    if fg_features.shape[0] == 0:
        raise ValueError("support_mask selects zero foreground patches")
    ref_mean = fg_features.mean(dim=0, keepdim=True)
    shield_per_bg = cosine_similarity_matrix(ref_mean, bg_bank, eps)[0]
    return ReferenceScoringContext(centroids=centroids, ref_mean=ref_mean,
                                   bg_bank=bg_bank, shield_per_bg=shield_per_bg)


def compute_global_bg(global_mean: torch.Tensor, bg_bank: torch.Tensor) -> torch.Tensor:
    """``cos(mu_global, m_i)`` for every background patch — the seed stage's shield.

    Target-independent, so it is computed once per reference set rather than per tile.

    NOT interchangeable with ``ReferenceScoringContext.shield_per_bg`` despite the
    similar role: that one shields with ``ref_mean`` (the unnormalized mean of the
    masked support features, run through the double-normalizing
    ``cosine_similarity_matrix``), this one with ``global_mean`` (the purification
    anchor, already unit). Kept as the raw matmul so the values are bit-identical to
    the per-tile expression it replaces.
    """
    return (global_mean.unsqueeze(0) @ bg_bank.T).squeeze(0)


def hybrid_cluster_tbs_scores(query: torch.Tensor, ctx: ReferenceScoringContext, *,
                              beta: float, top_k: int, shield_lambda: float,
                              penalty_power: float, hybrid_alpha: float,
                              chunk_size: int = DEFAULT_CHUNK_SIZE,
                              eps: float = DEFAULT_EPS) -> torch.Tensor:
    """Per-patch ``positive - penalty`` score. ``query`` is (N_query, C).

    ``query`` is normalized ONCE here rather than inside each of the three helpers
    below — at N_query = 32768, C = 1024 that was three 134 MiB allocations and three
    full passes per call. ``ctx.bg_bank`` arrives pre-normalized from
    ``build_candidate_context``; ``ctx.centroids`` and ``ctx.ref_mean`` do not, so they
    keep their normalization pass.
    """
    query = _l2_normalize(query, eps)
    positive = max_similarity_to_bank(query, ctx.centroids, chunk_size, eps,
                                      query_normalized=True)
    positive = blended_positive_part(query, positive, ctx.ref_mean, hybrid_alpha, chunk_size, eps,
                                     query_normalized=True)

    fwd_idx, fwd_sim = topk_similarities(query, ctx.bg_bank, top_k, chunk_size, eps,
                                         query_normalized=True, bank_normalized=True)
    gated = (fwd_sim - shield_lambda * ctx.shield_per_bg[fwd_idx]).clamp_min(0.0)
    return positive - aggregate_shielded_penalty(gated, beta, penalty_power)
