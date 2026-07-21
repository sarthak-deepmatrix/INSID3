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
  2. **Guarded 1D 2-means** (in ``_AsymmetricSeedStrategy.aggregate``, see
     ``models.adaptive_threshold.kmeans_1d_threshold_guarded``): a per-tile 1D
     2-means split of the final combined score ``S_k``, gated by two absolute
     score bounds and an R^2 (explained-variance) floor rather than a bare
     Otsu cut -- fitting fresh on a single tile's ``S_k`` with no cross-tile
     prior, an unguarded split has no way to know whether a lone mode is
     background or foreground. ``KMEANS_ABSOLUTE_BG_VETO`` drops the whole
     tile when even its best cluster can't plausibly be foreground;
     ``KMEANS_ABSOLUTE_FG_PASS`` keeps the whole tile when even its worst
     cluster is already confidently foreground; otherwise the 2-means split is
     trusted only if it explains at least ``KMEANS_MIN_R2`` of the score
     variance (a real bimodal separation, not two means dropped on unimodal
     noise) -- below that it falls back to a plain midpoint threshold.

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
matched clusters) or finds no prominent foreground mode. That fallback no longer
guarantees a seed, though: every candidate seed (GMM-selected or the argmax
fallback) must also clear ``SEED_CONFIDENCE_FLOOR`` on its raw ``s_patch`` score
to actually anchor the tile — if none does, the tile gets ZERO seeds and
``aggregate()`` returns an empty mask outright, rather than always keeping at
least one low-confidence cluster. The Final threshold step (the guarded 1D
2-means split on ``S_k``) still degenerates to seeds-only (``keep_local``
all-False before the seed union) when ``KMEANS_ABSOLUTE_BG_VETO`` fires because
even the best ``S_k`` in the tile can't plausibly be foreground.

Strategies hold a back-reference to the owning ``INSID3`` model and read its
live-tunable config (``merge_threshold`` / ``bg_beta`` / …) at call time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn.functional as F

from utils.clustering import compute_cluster_prototypes
from utils.patch_scoring_strategies import (
    aggregate_shielded_penalty, blended_positive_part, DEFAULT_CHUNK_SIZE, DEFAULT_EPS,
)

# Additive purity offset for the Seed GMM (see module docstring, point 1).
# Positive -> stricter than the natural valley, on purpose: a seed anchor
# should be near-certain foreground, not merely "above the fold".
SEED_GMM_OFFSET = 0.15

# Guardrails for the Final threshold's guarded 1D 2-means split (see module
# docstring, point 2, and models.adaptive_threshold.kmeans_1d_threshold_guarded):
#   - KMEANS_ABSOLUTE_BG_VETO: if even the tile's best S_k is below this, drop
#     the whole tile -- a 2-means split would otherwise still bisect pure noise.
#   - KMEANS_ABSOLUTE_FG_PASS: if even the tile's worst S_k is above this, keep
#     the whole tile -- everything is already confidently foreground.
#   - KMEANS_MIN_R2: the 2-means split is only trusted if it explains at least
#     this fraction of the S_k variance (a real bimodal separation); below it,
#     falls back to a plain midpoint threshold between the two guard bounds.
KMEANS_ABSOLUTE_BG_VETO = 0.30
KMEANS_ABSOLUTE_FG_PASS = 0.70
KMEANS_MIN_R2 = 0.60

# No longer applied in aggregate() -- the final-selection hard floor on S_k
# was removed (see SEED_CONFIDENCE_FLOOR below for its replacement, which
# gates seed_local instead of the post-split keep set). Kept as a module
# attribute only because insid3_seed_cluster_visual.py /
# insid3_sk_separability_ridgeline.py / insid3_sk_ridgeline_plot.py /
# insid3_linear_kde_ridgelines.py still read it to draw the historical floor
# line on their diagnostic plots.
KMEANS_SELECTION_FLOOR = 0.38

# Hard confidence floor on the SEED score itself (s_patch, not S_k): a cluster
# chosen by _select_seeds (GMM-selected, the single Star anchor, or the
# argmax fallback inside _gmm_seed_indices) only becomes an actual seed if it
# also clears this bar. Unlike the old KMEANS_SELECTION_FLOOR (which never
# touched seeds -- they were unioned in unconditionally), this can zero out
# the seed set entirely: a tile with no cluster confident enough to anchor on
# gets an empty final mask instead of being forced onto a low-confidence seed.
SEED_CONFIDENCE_FLOOR = 0.43

# Softening exponent applied to the area weight before it multiplies S_k (see
# module docstring / _AsymmetricSeedStrategy.aggregate): area_weight**AREA_WEIGHT_DELTA.
# 1.0 = raw candidate-coverage fraction (aggressive bleed veto); lower values
# pull the weight toward 1.0 so small, sparsely-covered satellite targets (a
# car flagged by only 1 of 9 merged-cluster pixels) aren't crushed alongside
# genuine cluster bleed (a roof dragging a whole roof+parking-lot cluster up).
# 0.5 (sqrt) was chosen as the documented middle ground: 0.16 -> 0.40.
AREA_WEIGHT_DELTA = 0.5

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
        # Same positive_part_hybrid blend as the hybrid_cluster_tbs candidate scorer
        # (utils.patch_scoring_strategies.blended_positive_part): positive^(1-a) *
        # sim_global^a, where sim_global is each matched cluster's cosine similarity
        # to the SAME single global_mean anchor the penalty shield below already
        # uses -- not a second, independent global prototype. alpha<=0 (the model
        # default) is a no-op. global_mean is populated whenever this strategy runs
        # (_needs_purification() is true for star/multi_anchor), but guard anyway.
        hybrid_alpha = getattr(self.model, "hybrid_alpha", 0.0)
        if hybrid_alpha > 0.0 and global_mean is not None:
            positive, _sim_global = blended_positive_part(
                protos_matched, positive, global_mean.unsqueeze(0), hybrid_alpha,
                DEFAULT_CHUNK_SIZE, DEFAULT_EPS)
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

        Every candidate seed from either topology must then clear
        ``SEED_CONFIDENCE_FLOOR`` on its raw ``s_patch`` score to actually become a
        seed; if none does, the tile has ZERO seeds and this returns an empty mask
        immediately (see module docstring). Intra-similarity is the max cosine
        (original, non-debiased feature space) to ANY surviving seed, so a candidate
        survives if it structurally matches one mode. The final mask is the union of
        the seed clusters and every candidate cluster whose ``S_k`` (combined via the
        model's ``sk_fusion_method`` -- ``"additive"`` or ``"multiplicative"``, see
        module docstring) survives the guarded 1D 2-means split (see module docstring
        point 2 / ``models.adaptive_threshold.kmeans_1d_threshold_guarded``) fit fresh
        on ``S_k`` itself (no fixed ``seed_alpha``). ``S_k`` is then scaled by a
        softened area weight (candidate-covered fraction of the cluster, see
        ``AREA_WEIGHT_DELTA``) before that split -- a veto against Cluster
        Bleed. Seeds are unioned in regardless of their post-weight ``S_k``.
        """
        device = cluster_labels.device
        # Diagnostics for external capture tooling (dev/insid3_candidate_score_capture):
        # reset first so an early return never leaves a previous tile's values behind.
        self.last_diagnostics = None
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

        # Hard confidence gate on the seed score itself (SEED_CONFIDENCE_FLOOR): a
        # cluster must clear this bar on its raw s_patch to actually anchor as a
        # seed, even if _select_seeds chose it via its own argmax fallback. There is
        # no further fallback past this point -- a tile can end up with zero seeds.
        seed_local = seed_local[s_patch[seed_local] >= SEED_CONFIDENCE_FLOOR]
        if seed_local.numel() == 0:
            return torch.zeros(h, w, dtype=torch.bool, device=device)

        # Multi-modal intra-similarity: max cosine (original space) to any seed cluster.
        feat_tgt_flat = feat_tgt[0].reshape(feat_tgt.shape[1], -1).permute(1, 0)
        orig_protos = compute_cluster_prototypes(feat_tgt_flat, cluster_labels.view(-1), K)  # (K, C)
        seed_protos = orig_protos[matched_ids[seed_local]]          # (S_seed, C)
        matched_orig = orig_protos[matched_ids]                     # (M, C)
        s_intra = (matched_orig @ seed_protos.T).max(dim=1).values  # (M,) max-pool over seeds

        # Combined score → union of seeds and clusters passing the guarded 1D
        # 2-means split (models.adaptive_threshold.kmeans_1d_threshold_guarded,
        # see module docstring point 2 / KMEANS_ABSOLUTE_BG_VETO / _FG_PASS /
        # _MIN_R2 above). Unlike Otsu, this has a genuine "no foreground" gate
        # (KMEANS_ABSOLUTE_BG_VETO) baked in, so a sparse/noise-only tile drops
        # cleanly to an empty keep-set instead of bisecting the noise; seeds
        # are unioned in regardless via keep_local[seed_local] = True below.
        S_k = _combine_sk(s_patch, s_patch_pos, s_intra, self.model.sk_fusion_method)  # (M,)

        # Area weight: candidate-covered fraction of each matched cluster, softened
        # by AREA_WEIGHT_DELTA (see module docstring) -- a geometric veto against
        # Cluster Bleed (a candidate-aligned sub-region dragging a much larger,
        # semantically-mixed cluster above threshold) without zeroing out clusters
        # the sparse hybrid_cluster_tbs candidate mask only partially covers.
        all_ids, all_counts = cluster_labels[cluster_labels >= 0].unique(return_counts=True)
        total_by_id = torch.zeros(K, device=device)
        total_by_id[all_ids] = all_counts.float()
        cand_ids, cand_counts = cluster_labels[matched_mask].unique(return_counts=True)
        cand_by_id = torch.zeros(K, device=device)
        cand_by_id[cand_ids] = cand_counts.float()
        area_weight = (cand_by_id[matched_ids] / total_by_id[matched_ids]).clamp(0.0, 1.0)
        S_k = S_k * area_weight.clamp_min(1e-6).pow(AREA_WEIGHT_DELTA)

        S_k_np = S_k.detach().to(torch.float64).cpu().numpy()
        from models.adaptive_threshold import kmeans_1d_threshold_guarded  # lazy: see _gmm_seed_indices
        keep_local_np, kmeans_info = kmeans_1d_threshold_guarded(
            S_k_np, min_r2=KMEANS_MIN_R2,
            absolute_bg_veto=KMEANS_ABSOLUTE_BG_VETO, absolute_fg_pass=KMEANS_ABSOLUTE_FG_PASS,
            return_info=True,
        )
        keep_local = torch.from_numpy(keep_local_np).to(device=device)
        keep_local[seed_local] = True                               # seeds always kept

        # Stash the per-matched-cluster seed-stage scores for external capture
        # tooling (dev/insid3_candidate_score_capture reads this right after
        # aggregate() returns, on the same thread). S_k is the area-weighted
        # value the Final threshold actually split above; kmeans_info carries
        # which branch fired (see kmeans_1d_threshold_guarded's return_info).
        self.last_diagnostics = {
            "matched_ids": matched_ids.detach(),
            "s_patch": s_patch.detach(),
            "s_intra": s_intra.detach(),
            "S_k": S_k.detach(),
            "seed_local": seed_local.detach(),
            "kmeans_info": kmeans_info,
        }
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
