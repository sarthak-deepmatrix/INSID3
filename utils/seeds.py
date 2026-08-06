"""Seed selection and cluster aggregation (docs/APPROACH.md §6).

Candidates are found per *patch* (§4), but everything from here scores per
*cluster* — the clustering is what carries a confident patch's decision across
to its less-confident neighbours.

The stage runs in four parts:

1. **semantic_score** — how much a cluster resembles the *reference class*.
   Structurally the same asymmetric equation as the candidate scorer, applied to
   cluster prototypes instead of raw patches. One equation, two call sites, which
   is why ``hybrid_alpha`` / ``shield_lambda`` / ``penalty_power`` affect both.
2. **Seed set** — a 1-D GMM fit fresh per tile on ``semantic_score``, plus a
   purity margin, then a hard confidence floor.
3. **structural_score** — how much a cluster resembles *this tile's seeds*: max
   cosine to any seed, computed in the ORIGINAL (non-debiased) feature space.
4. **combined_score**, the area weight, and the final guarded 2-means cutoff.

Fusion is multiplicative: ``combined_score = SiLU(semantic_score) *
structural_score``. SiLU gates the semantic term smoothly (a negative semantic
match is heavily damped rather than exactly zeroed, so it cannot flip the sign of
a positive structural one), and the product then acts as an AND-gate — a cluster
with a strong semantic match but weak structural similarity to the seeds, or vice
versa, gets crushed toward zero even though one signal was strong.

Naming: docs/APPROACH.md writes these as ``s_patch_k``, ``s_intra_k`` and
``S_k``. Those symbols are kept in the equations below so the derivation stays
followable, but the code uses the descriptive names — ``s_patch`` in particular
was actively misleading, since it scores a *cluster*, not a patch.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .gmm import gmm_bayes_threshold_calibrated, kmeans_1d_threshold_guarded
from .clustering import compute_cluster_prototypes
from .scoring import (
    DEFAULT_CHUNK_SIZE,
    aggregate_shielded_penalty,
    blended_positive_part,
    compute_global_bg,
    topk_similarities,
)


def _gmm_seed_indices(semantic_score: torch.Tensor, gmm_offset: float) -> torch.Tensor:
    """Candidate seed set: clusters clearing a per-tile GMM Bayes crossing plus a
    purity margin. Falls back to the single argmax cluster when the fit cannot
    run (too few matched clusters) or finds no prominent foreground mode.

    The margin is deliberately stricter than the natural valley: seeds only need
    to be *pure*, not complete, because the structural stage pulls in the fringe.
    """
    scores_np = semantic_score.detach().to(torch.float64).cpu().numpy()
    thr, _ = gmm_bayes_threshold_calibrated(scores_np, offset=gmm_offset)
    if np.isfinite(thr):
        seed_local = torch.nonzero(semantic_score >= thr, as_tuple=False).squeeze(1)
        if seed_local.numel() > 0:
            return seed_local
    return torch.argmax(semantic_score).reshape(1)


def semantic_cluster_scores(protos_matched: torch.Tensor,
                              valid_centroids: torch.Tensor | None,
                              global_mean: torch.Tensor | None,
                              bg_bank: torch.Tensor | None,
                              *, bg_beta: float, bg_top_k: int, shield_lambda: float,
                              penalty_power: float, hybrid_alpha: float,
                              global_bg: torch.Tensor | None = None) -> torch.Tensor:
    """Per-cluster resemblance to the reference class (``s_patch_k`` in §6.1) —
    the §4 candidate equation applied to cluster prototypes::

        semantic_score[k] = max_c cos(p_k, mu_c)                       # multi-modal positive
                          - beta * ( mean_topk ReLU( cos(p_k, m_i)
                             - lambda * cos(mu_global, m_i) ) )^rho    # shielded penalty

    Note the asymmetry, which is the design: **many anchors to match against,
    one anchor to shield with.** A distractor can resemble a single foreground
    mode, but the shield is computed against the aggregate ``global_mean``, so it
    cannot hide behind one noise mode.

    ``protos_matched`` is (M, C) debiased and L2-normalized. An empty ``bg_bank``
    collapses the score to the positive part; empty ``valid_centroids`` yields a
    zero positive part.

    ``global_bg`` is ``cos(mu_global, m_i)`` over the bank. It depends only on the
    reference set, so callers inside the tile loop pass the value cached alongside the
    bank; ``None`` recomputes it here so an external caller still works.
    """
    M = protos_matched.shape[0]
    if valid_centroids is None or valid_centroids.shape[0] == 0:
        positive = torch.zeros(M, device=protos_matched.device, dtype=protos_matched.dtype)
    else:
        positive = (protos_matched @ valid_centroids.T).max(dim=1).values

    if global_mean is not None:
        positive = blended_positive_part(
            protos_matched, positive, global_mean.unsqueeze(0), hybrid_alpha, DEFAULT_CHUNK_SIZE)

    if bg_bank is None or bg_bank.shape[0] == 0 or global_mean is None:
        return positive

    # bg_bank is pre-normalized by build_candidate_context (the bank is fixed across every
    # tile), and protos_matched arrives L2-normalized, so both normalization passes are
    # skipped. Chunked over the M query rows rather than a single (M, N_bg) matmul: that
    # matrix was the one unbounded allocation left on this path (140 MiB at M=100,
    # N_bg=350k, and it grows with the reference count). Values are unchanged — chunking
    # is over query rows only, and every chunk still scores the whole bank, so the
    # returned indices remain original bank row ids.
    if global_bg is None:
        global_bg = compute_global_bg(global_mean, bg_bank)     # (N_bg,) cos(mu_global, m_i)
    fwd_idx, fwd_sim = topk_similarities(
        protos_matched, bg_bank, bg_top_k, DEFAULT_CHUNK_SIZE,
        query_normalized=True, bank_normalized=True)
    gated = (fwd_sim - shield_lambda * global_bg[fwd_idx]).clamp_min(0.0)
    return positive - aggregate_shielded_penalty(gated, bg_beta, penalty_power)


def aggregate(candidate_mask: torch.Tensor, cluster_labels: torch.Tensor,
              cluster_protos: torch.Tensor, K: int, feat_tgt: torch.Tensor,
              h: int, w: int, *, valid_centroids: torch.Tensor | None,
              global_mean: torch.Tensor | None, seed_bg_bank: torch.Tensor | None,
              params, seed_global_bg: torch.Tensor | None = None,
              ) -> tuple[torch.Tensor, dict | None]:
    """Final (h, w) boolean mask for one tile, plus a diagnostics dict.

    Matched clusters are those containing at least one candidate patch. Seeds are
    the confident subset of those; every matched cluster is then kept or dropped
    by the guarded 2-means split on ``combined_score``, with seeds unioned back in
    unconditionally — a seed that fails its own post-area-weight score still
    survives.

    ``params`` supplies the tunables (see :class:`INSID3.models.insid3.SeedParams`).
    """
    device = cluster_labels.device
    matched_mask = candidate_mask & (cluster_labels >= 0)
    if matched_mask.sum() == 0:
        return candidate_mask, None

    matched_ids = cluster_labels[matched_mask].unique()
    protos_matched = cluster_protos[matched_ids]                # (M, C) debiased, L2-normed
    semantic_score = semantic_cluster_scores(
        protos_matched, valid_centroids, global_mean, seed_bg_bank,
        bg_beta=params.bg_beta, bg_top_k=params.bg_top_k,
        shield_lambda=params.shield_lambda, penalty_power=params.penalty_power,
        hybrid_alpha=params.hybrid_alpha, global_bg=seed_global_bg)

    # Seed set, then the hard confidence gate. This is the single most
    # consequential veto in the pipeline: there is no fallback past it. A tile
    # whose best cluster cannot clear the floor returns EMPTY, even though §4
    # found candidate patches and the GMM's argmax fallback nominated one. When a
    # tile is unexpectedly blank, check this first.
    seed_local = _gmm_seed_indices(semantic_score, params.seed_gmm_offset)
    seed_local = seed_local[semantic_score[seed_local] >= params.seed_confidence_floor]
    if seed_local.numel() == 0:
        return torch.zeros(h, w, dtype=torch.bool, device=device), None

    # Structural resemblance to the seeds, in the ORIGINAL non-debiased space:
    # debiasing strips the positional component that carries *structural*
    # similarity, which is precisely what this term wants to measure. Max-pooling
    # over seeds means a cluster survives by matching any ONE mode.
    feat_tgt_flat = feat_tgt[0].reshape(feat_tgt.shape[1], -1).permute(1, 0)
    orig_protos = compute_cluster_prototypes(feat_tgt_flat, cluster_labels.view(-1), K)
    seed_protos = orig_protos[matched_ids[seed_local]]
    structural_score = (orig_protos[matched_ids] @ seed_protos.T).max(dim=1).values

    combined_score = F.silu(semantic_score) * structural_score

    # Area weight: the candidate-covered fraction of each matched cluster,
    # softened by an exponent. Without it a small candidate-aligned sub-region can
    # drag a much larger, semantically-mixed cluster above threshold — one true
    # roof pulling in the whole block it was clustered with. The exponent softens
    # rather than applies the veto raw, because the candidate mask is sparse by
    # design and genuine clusters are often only partially covered.
    all_ids, all_counts = cluster_labels[cluster_labels >= 0].unique(return_counts=True)
    total_by_id = torch.zeros(K, device=device)
    total_by_id[all_ids] = all_counts.float()
    cand_ids, cand_counts = cluster_labels[matched_mask].unique(return_counts=True)
    cand_by_id = torch.zeros(K, device=device)
    cand_by_id[cand_ids] = cand_counts.float()
    area_weight = (cand_by_id[matched_ids] / total_by_id[matched_ids]).clamp(0.0, 1.0)
    combined_score = combined_score * area_weight.clamp_min(1e-6).pow(params.area_weight_delta)

    keep_np, kmeans_info = kmeans_1d_threshold_guarded(
        combined_score.detach().to(torch.float64).cpu().numpy(),
        min_r2=params.kmeans_min_r2,
        absolute_bg_veto=params.kmeans_absolute_bg_veto,
        absolute_fg_pass=params.kmeans_absolute_fg_pass)
    keep_local = torch.from_numpy(keep_np).to(device=device)
    keep_local[seed_local] = True  # seeds always kept

    # Keys follow the code's names, not APPROACH.md's symbols (semantic_score =
    # s_patch_k, structural_score = s_intra_k, combined_score = the area-weighted
    # S_k the threshold actually split on).
    diagnostics = {
        "matched_ids": matched_ids.detach(),
        "semantic_score": semantic_score.detach(),
        "structural_score": structural_score.detach(),
        "combined_score": combined_score.detach(),
        "seed_local": seed_local.detach(),
        "kmeans_info": kmeans_info,
    }

    keep_set = torch.zeros(K, dtype=torch.bool, device=device)
    keep_set[matched_ids[keep_local]] = True
    final_mask = torch.zeros(h, w, dtype=torch.bool, device=device)
    valid = cluster_labels >= 0
    final_mask[valid] = keep_set[cluster_labels[valid]]
    return final_mask, diagnostics
