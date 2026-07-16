"""Seed selection + cluster aggregation strategies for INSID3 (strategy pattern).

Extracted verbatim from ``models/insid3.py``. Each ``seed_method`` —
``cross_sim_argmax`` (legacy) / ``star`` / ``multi_anchor`` — is a
:class:`SeedStrategy` that, given the candidate mask and the target's cluster
partition, selects seed cluster(s) and aggregates the rest into the final mask.

``cross_sim_argmax`` is the legacy path (argmax cross-sim to ``ref_prototype`` +
area-weighted merge). ``star`` / ``multi_anchor`` share the Phase-4 asymmetric
``s_patch_k`` (positive = max over purified ``valid_centroids``; penalty =
``global_mean`` shield, λ-discounted) and diverge only in seed-set construction.

Both the seed set and the final Phase-4 cutoff are now dynamic, dual-GMM
thresholds fit fresh per tile on the continuous score itself — no fixed
``seed_score_threshold`` / ``seed_alpha`` hyperparameters:

  1. **Seed GMM** (``_gmm_seed_indices``): a Bayes-crossing 1D GMM on
     ``s_patch`` (the ``s^cross_k`` scores) plus a purity offset
     (``SEED_GMM_OFFSET``) that pushes the cut up the foreground slope, so
     only near-certain clusters anchor the seed set — deliberately less
     inclusive than the natural valley, since Phase 4 pulls good "fringe"
     clusters back in via ``s_intra`` rather than admitting them as anchors
     directly.
  2. **Final Otsu** (in ``_AsymmetricSeedStrategy.aggregate``): a histogram
     Otsu (max between-class variance) threshold + ``FINAL_OTSU_OFFSET``
     purity margin (default ``0.0`` = the natural Otsu cut, no bias) on the
     final combined score ``S_k``, thresholding the fully-aggregated
     continuous score. Because this Otsu fits fresh on a single tile's ``S_k``
     with no cross-tile prior, its raw cut is caged by three sanity clamps
     (``FINAL_OTSU_MIN_THRESHOLD`` / ``FINAL_OTSU_MAX_THRESHOLD`` /
     ``FINAL_OTSU_DEAD_TILE_MAX``, see their definitions) rather than trusted
     directly: a sparse tile's near-zero cut is floored up so noise can't
     cross it, a dense tile's aggressively-high cut is capped down so it can't
     cannibalize real fringe clusters, and a tile whose best candidate can't
     plausibly be foreground skips Otsu entirely.

``S_k`` is combined via a pluggable ``sk_fusion_method`` (see ``build_seed_strategy``
/ the owning model's ``sk_fusion_method`` config):

  - ``"additive"`` (default): ``S_k = (1-ω)·s_patch_k + ω·s_intra_k``, on the raw
    (unclamped) ``s_patch_k``. Each signal contributes independently, weighted by
    ``ω`` — a low score on either term no longer crushes ``S_k`` toward zero.
  - ``"multiplicative"``: ``S_k = SiLU(s_patch_k)·s_intra_k``, the historical
    product. SiLU-gates ``s_patch_k`` first (a smooth alternative to a hard ReLU
    gate — negative semantic matches are heavily damped rather than exactly
    zeroed, so a negative match still can't flip the sign of a positive
    structural one), then acts as an AND-gate/veto — a cluster with strong
    semantic match but weak structural similarity to the seeds, or vice versa,
    gets crushed toward zero even though one signal was strong.

The Seed GMM falls back to the single argmax cluster when it can't fit (too few
matched clusters) or finds no prominent foreground mode — the same "at least
one seed" guarantee the old fixed thresholds provided via their own fallback.
The Final Otsu step degenerates to seeds-only (``keep_local`` all-False before
the seed union) in two cases: too few matched clusters (<8) for a histogram to
be built, or the Dead Tile Veto firing because even the best ``S_k`` in the
tile is below ``FINAL_OTSU_DEAD_TILE_MAX``.

Strategies hold a back-reference to the owning ``INSID3`` model and read its
live-tunable config (``merge_threshold`` / ``bg_beta`` / …) at call time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn.functional as F

from utils.clustering import compute_cluster_prototypes
from utils.patch_scoring_strategies import aggregate_shielded_penalty

# Additive purity offset for the Seed GMM (see module docstring, point 1).
# Positive -> stricter than the natural valley, on purpose: a seed anchor
# should be near-certain foreground, not merely "above the fold".
SEED_GMM_OFFSET = 0.15

# Additive purity offset for the Final Otsu cut (see module docstring, point 2).
# 0.0 = the natural Otsu split, no bias.
FINAL_OTSU_OFFSET = 0.0

# Sanity clamps on the Final Otsu cut. Unlike the module-level "otsu" voting
# method (which runs over a whole interaction), this Otsu fits fresh on each
# tile's own S_k histogram -- with no cross-tile prior, it has no way to know
# whether a lone mode is background or foreground, so it must be caged:
#   - Sparse Tile Floor: on a near-empty tile Otsu bisects noise near zero and
#     drags the cut down with it -- clamp it back up so noise can't cross.
#   - Dense Tile Ceiling: on an all-foreground tile Otsu still tries to split
#     the one mode in half and cannibalizes real fringe clusters -- clamp it
#     back down so it can't cut into the foreground.
#   - Dead Tile Veto: if even the best candidate in the tile is below this,
#     skip Otsu entirely rather than let it hallucinate a split in pure noise.
FINAL_OTSU_MIN_THRESHOLD = 0.15
FINAL_OTSU_MAX_THRESHOLD = 0.40
FINAL_OTSU_DEAD_TILE_MAX = 0.20

# Blend weight for the additive S_k combination (see module docstring): S_k =
# (1-OMEGA)*s_patch_k + OMEGA*s_intra_k. 0.35 weights the semantic s_patch
# score at 65% while letting the structural s_intra score contribute 35%
# without acting as a veto on either term. Unused by the multiplicative
# fusion (no blend weight -- see _combine_sk below).
OMEGA = 0.35

VALID_SK_FUSION_METHODS = ("additive", "multiplicative")


def _combine_sk(s_patch: torch.Tensor, s_patch_pos: torch.Tensor, s_intra: torch.Tensor,
                 fusion_method: str) -> torch.Tensor:
    """Combine the semantic (``s_patch``) and structural (``s_intra``) per-cluster
    scores into the final ``S_k`` used by the Final GMM threshold. See the module
    docstring for the ``"additive"`` vs. ``"multiplicative"`` formulas."""
    if fusion_method == "additive":
        return (1.0 - OMEGA) * s_patch + OMEGA * s_intra
    if fusion_method == "multiplicative":
        return s_patch_pos * s_intra
    raise ValueError(
        f"sk_fusion_method must be one of {list(VALID_SK_FUSION_METHODS)}, got {fusion_method!r}")


def _gmm_seed_indices(s_patch: torch.Tensor) -> torch.Tensor:
    """Dynamic seed set: clusters clearing a GMM Bayes-crossing threshold +
    SEED_GMM_OFFSET purity margin on ``s_patch``, fit fresh per tile. Falls
    back to the single argmax cluster when the fit can't run (too few matched
    clusters for the 1D GMM) or finds no prominent foreground mode."""
    # Lazy import: models.adaptive_threshold is reached via the `models` package,
    # whose __init__ imports models.insid3, which imports THIS module at module
    # level -- a top-level import here would deadlock that circular chain (the
    # same reason utils/candidate_strategies.py and models/insid3.py both import
    # adaptive_threshold lazily instead of at module scope).
    from models.adaptive_threshold import gmm_bayes_threshold_calibrated
    s_np = s_patch.detach().to(torch.float64).cpu().numpy()
    thr, _ = gmm_bayes_threshold_calibrated(s_np, offset=SEED_GMM_OFFSET)
    if np.isfinite(thr):
        seed_local = torch.nonzero(s_patch >= thr, as_tuple=False).squeeze(1)
        if seed_local.numel() > 0:
            return seed_local
    return torch.argmax(s_patch).reshape(1)


class SeedStrategy(ABC):
    """Base class for seed selection / cluster aggregation. Holds a model back-ref."""

    def __init__(self, model):
        self.model = model

    @abstractmethod
    def aggregate(
        self,
        candidate_mask: torch.Tensor,
        cluster_labels: torch.Tensor,
        cluster_protos: torch.Tensor,
        K: int,
        ref_prototype: torch.Tensor,
        feat_tgt: torch.Tensor,
        feat_tgt_deb: torch.Tensor,
        h: int,
        w: int,
        *,
        valid_centroids: torch.Tensor | None = None,
        global_mean: torch.Tensor | None = None,
        seed_bg_bank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the (h, w) boolean final mask."""
        ...


class CrossSimArgmaxStrategy(SeedStrategy):
    """Legacy: argmax cross-sim to ref_prototype + area-weighted merge."""

    def aggregate(self, candidate_mask, cluster_labels, cluster_protos, K,
                  ref_prototype, feat_tgt, feat_tgt_deb, h, w, *,
                  valid_centroids=None, global_mean=None, seed_bg_bank=None):
        """Select the seed cluster and aggregate remaining clusters."""
        matched_mask = candidate_mask & (cluster_labels >= 0)
        if matched_mask.sum() == 0:
            return candidate_mask

        matched_ids, n_pixels = cluster_labels[matched_mask].unique(return_counts=True)

        # Area weighting
        all_areas = cluster_labels[cluster_labels >= 0].unique(return_counts=True)[1]
        per_cluster = torch.zeros(K, device=cluster_labels.device)
        per_cluster[matched_ids] = n_pixels.float()
        area_weights = per_cluster / all_areas

        # Seed selection: cluster with highest cross-image similarity
        protos_matched = cluster_protos[matched_ids]
        cross_sim_matched = (ref_prototype.T @ protos_matched.T).squeeze(0)
        seed_idx = int(torch.argmax(cross_sim_matched).item())
        seed_id = matched_ids[seed_idx].item()

        # Intra-image similarity to seed (original feature space)
        feat_tgt_flat = feat_tgt[0].reshape(feat_tgt.shape[1], -1).permute(1, 0)
        orig_protos = compute_cluster_prototypes(
            feat_tgt_flat, cluster_labels.view(-1), K
        )
        intra_sim = torch.einsum('c,kc->k', orig_protos[seed_id], orig_protos)

        # Cross-image similarity per cluster (debiased space)
        fg_sim = torch.einsum('bchw,cd->bhw', feat_tgt_deb, ref_prototype).squeeze(0)
        cross_sim = torch.empty(K, device=fg_sim.device, dtype=fg_sim.dtype)
        for k in range(K):
            idx = (cluster_labels == k)
            cross_sim[k] = fg_sim[idx].mean() if idx.any() else 0.0

        # Combined score
        combined = cross_sim * intra_sim
        area_weights[seed_id] = 1.0
        combined *= area_weights

        final_mask = torch.zeros(h, w, dtype=torch.bool, device=cluster_labels.device)
        valid = cluster_labels >= 0
        final_mask[valid] = combined[cluster_labels[valid]] > self.model.merge_threshold
        return final_mask


class _AsymmetricSeedStrategy(SeedStrategy):
    """Shared Phase-4 star / multi_anchor aggregation; subclasses pick the seed set."""

    @abstractmethod
    def _select_seeds(self, s_patch: torch.Tensor, s_patch_pos: torch.Tensor) -> torch.Tensor:
        """Return the seed-set indices (into matched_ids)."""
        ...

    def _asymmetric_patch_scores(
        self,
        protos_matched: torch.Tensor,
        valid_centroids: torch.Tensor | None,
        global_mean: torch.Tensor | None,
        bg_bank: torch.Tensor | None,
    ) -> torch.Tensor:
        """Phase-4 asymmetric ``s_patch_k`` for the matched candidate clusters.

        ::

            s_patch[k] = max_c cos(p_k, mu_c)                        # positive: valid_centroids (multi-modal)
                       - beta * ( mean_topk_bg ReLU( cos(p_k, m_i)   # penalty: cluster vs top-k background
                                    - lambda * cos(mu_global, m_i) ) )^penalty_power  # shield: single global_mean

        ``protos_matched`` are (M, C) L2-normalized debiased prototypes of the matched
        clusters; ``valid_centroids`` (M_c, C) and ``global_mean`` (C,) are the purified
        anchors from Phase 1; ``bg_bank`` is the reference background pool. An empty
        ``bg_bank`` collapses the score to the positive part; empty ``valid_centroids``
        yields a zero positive part. Returns (M,) scores.
        """
        M = protos_matched.shape[0]
        device = protos_matched.device
        if valid_centroids is None or valid_centroids.shape[0] == 0:
            positive = torch.zeros(M, device=device, dtype=protos_matched.dtype)
        else:
            # Positive part: max cosine similarity to ANY purified centroid.
            positive = (protos_matched @ valid_centroids.T).max(dim=1).values  # (M,)
        if bg_bank is None or bg_bank.shape[0] == 0 or global_mean is None:
            return positive
        bg = F.normalize(bg_bank, p=2, dim=1)                       # (N_bg, C)
        cluster_bg = protos_matched @ bg.T                          # (M, N_bg) cos(p_k, m_i)
        global_bg = (global_mean.unsqueeze(0) @ bg.T).squeeze(0)    # (N_bg,) cos(mu_global, m_i)
        k = min(self.model.bg_top_k, bg.shape[0])
        fwd_sim, fwd_idx = cluster_bg.topk(k, dim=1)                # top-k background per cluster
        shield = global_bg[fwd_idx]                                 # (M, k)
        gated = (fwd_sim - self.model.shield_lambda * shield).clamp_min(0.0)  # ReLU gate, (M, k)
        # Same shielded-top-k penalty core as the hybrid_cluster_tbs scorer
        # (utils.patch_scoring_strategies.aggregate_shielded_penalty): seed s_patch and
        # the candidate score share one equation. reduce="mean" = avg over the k
        # background matches (bg_top_k-invariant); penalty_power raises the aggregate.
        penalty = aggregate_shielded_penalty(
            gated, self.model.bg_beta, self.model.penalty_power, reduce="mean")
        return positive - penalty

    def aggregate(self, candidate_mask, cluster_labels, cluster_protos, K,
                  ref_prototype, feat_tgt, feat_tgt_deb, h, w, *,
                  valid_centroids=None, global_mean=None, seed_bg_bank=None):
        """Phase-4 star / multi_anchor aggregation over the candidate clusters.

        Both topologies score every candidate cluster with the SAME asymmetric
        ``s_patch_k`` (:meth:`_asymmetric_patch_scores`) and diverge only in seed
        selection (:meth:`_select_seeds`):

          - ``star``:         seed set = {argmax s_patch} (single Star anchor).
          - ``multi_anchor``: seed set = clusters clearing the Seed GMM (see
            ``_gmm_seed_indices``), with a fallback to the single argmax.

        Intra-similarity is the max cosine (original, non-debiased feature space) to
        ANY seed, so a candidate survives if it structurally matches one mode. The
        final mask is the union of the seed clusters and every candidate cluster
        whose ``S_k`` (combined via the model's ``sk_fusion_method`` -- ``"additive"``
        or ``"multiplicative"``, see module docstring) clears a Final-Otsu
        threshold + ``FINAL_OTSU_OFFSET`` fit fresh on ``S_k`` itself
        (no fixed ``seed_alpha``). No area weighting.
        """
        device = cluster_labels.device
        matched_mask = candidate_mask & (cluster_labels >= 0)
        if matched_mask.sum() == 0:
            return candidate_mask

        matched_ids = cluster_labels[matched_mask].unique()          # candidate cluster ids
        protos_matched = cluster_protos[matched_ids]                 # (M, C) debiased, L2-normed
        s_patch = self._asymmetric_patch_scores(
            protos_matched, valid_centroids, global_mean, seed_bg_bank)  # (M,)
        s_patch_pos = F.silu(s_patch)

        # Seed set (indices into matched_ids) — topology-specific.
        seed_local = self._select_seeds(s_patch, s_patch_pos)

        # Multi-modal intra-similarity: max cosine (original space) to any seed cluster.
        feat_tgt_flat = feat_tgt[0].reshape(feat_tgt.shape[1], -1).permute(1, 0)
        orig_protos = compute_cluster_prototypes(feat_tgt_flat, cluster_labels.view(-1), K)  # (K, C)
        seed_protos = orig_protos[matched_ids[seed_local]]          # (S_seed, C)
        matched_orig = orig_protos[matched_ids]                     # (M, C)
        s_intra = (matched_orig @ seed_protos.T).max(dim=1).values  # (M,) max-pool over seeds

        # Combined score → union of seeds and clusters passing the Final Otsu
        # threshold (max between-class variance on the S_k histogram) +
        # FINAL_OTSU_OFFSET. offset=0.0 (module default) = the natural Otsu split.
        # Otsu has no "no foreground" gate (unlike the Seed GMM's presence gate),
        # so this always returns a finite cut when there are >=8 matched clusters;
        # seeds are unioned in regardless via keep_local[seed_local] = True below.
        #
        # Sanity clamps (see FINAL_OTSU_MIN/MAX_THRESHOLD, FINAL_OTSU_DEAD_TILE_MAX
        # above): this Otsu fits fresh per tile with no cross-tile prior, so its
        # unclamped cut is dangerous at both extremes -- near-zero on a sparse
        # tile (noise crosses the line) and cannibalizing-high on a dense one
        # (real fringe clusters get cut). The dead-tile veto short-circuits Otsu
        # entirely when the tile's best candidate can't plausibly be foreground.
        S_k = _combine_sk(s_patch, s_patch_pos, s_intra, self.model.sk_fusion_method)  # (M,)
        S_k_np = S_k.detach().to(torch.float64).cpu().numpy()
        if float(S_k_np.max()) < FINAL_OTSU_DEAD_TILE_MAX:
            keep_local = torch.zeros_like(S_k, dtype=torch.bool)
        else:
            from models.adaptive_threshold import otsu  # lazy: see _gmm_seed_indices
            final_thr = otsu(S_k_np) + FINAL_OTSU_OFFSET
            final_thr = min(max(final_thr, FINAL_OTSU_MIN_THRESHOLD), FINAL_OTSU_MAX_THRESHOLD)
            keep_local = S_k >= float(final_thr)
        keep_local[seed_local] = True                               # seeds always kept
        keep_ids = matched_ids[keep_local]

        keep_set = torch.zeros(K, dtype=torch.bool, device=device)
        keep_set[keep_ids] = True
        final_mask = torch.zeros(h, w, dtype=torch.bool, device=device)
        valid = cluster_labels >= 0
        final_mask[valid] = keep_set[cluster_labels[valid]]
        return final_mask


class StarStrategy(_AsymmetricSeedStrategy):
    """Single Star anchor: seed set = {argmax s_patch}."""

    def _select_seeds(self, s_patch, s_patch_pos):
        return torch.argmax(s_patch).reshape(1)


class MultiAnchorStrategy(_AsymmetricSeedStrategy):
    """Dynamic seed set via the Seed GMM (see ``_gmm_seed_indices``); fallback
    to the single argmax when the fit can't run or finds no foreground mode."""

    def _select_seeds(self, s_patch, s_patch_pos):
        return _gmm_seed_indices(s_patch)


# ──────── Factory ────────

VALID_SEED_METHODS = ("cross_sim_argmax", "star", "multi_anchor")

_REGISTRY = {
    "cross_sim_argmax": CrossSimArgmaxStrategy,
    "star": StarStrategy,
    "multi_anchor": MultiAnchorStrategy,
}


def build_seed_strategy(method: str, model) -> SeedStrategy:
    """Construct the seed selection / aggregation strategy for ``method``."""
    if method not in _REGISTRY:
        raise ValueError(
            f"seed_method must be one of {list(VALID_SEED_METHODS)}, got {method!r}")
    return _REGISTRY[method](model)
