"""Candidate-patch localization strategies for INSID3 (strategy pattern).

Extracted verbatim from ``models/insid3.py``. Each ``candidate_method`` —
``vote`` / ``contrastive`` / ``hybrid_cluster_tbs`` / ``spatial_trap`` — is a
:class:`CandidateStrategy` that (a) optionally contributes target-independent
reference context (FAISS indices, the hybrid support/background banks) and (b)
produces a per-tile boolean candidate mask.

Each strategy holds a back-reference to the owning ``INSID3`` model and reads its
*live-tunable* config (``bg_beta`` / ``bg_gamma`` / ``voting_method`` / … — which
the preview app mutates at runtime) at call time, so those live toggles keep
working exactly as before. Per-instance state (the one-time-log flags, the cached
hybrid scorer) lives on the strategy. This is a pure extraction — byte-identical
to the original inline methods.
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn.functional as F

from utils.data import downsample_mask
from utils import insid3_logging

logger = logging.getLogger(__name__)


def target_grid_hw(feat_tgt_deb: torch.Tensor) -> tuple[int, int]:
    """(h, w) of the TARGET feature grid, derived dynamically from the tensor itself.

    DINOv3 emits exactly one patch token per ``patch_size``x``patch_size`` pixel
    block, so the encoder's own output is already
    ``(target_image_height // patch_size, target_image_width // patch_size)`` --
    e.g. 1024/16 = 64 at the default ``image_size``. Reading it off the tensor
    tracks any ``image_size``/patch-size change automatically, with no hardcoded
    64 and no arithmetic to keep in sync.

    Why not ``ctx["h"]/ctx["w"]``: those are the ANCHOR (reference) grid dims
    -- ``ha``/``wa`` -- set from ``feat_refs_deb.shape`` in
    ``INSID3._build_reference_context``. They EQUAL the target's only because
    ``utils.data.build_transform`` resizes both the reference and the target to
    the same square ``image_size``; nothing about the target path guarantees it.
    Using the anchor's dims to reshape a target grid is therefore correct only by
    that coincidence -- if the two sides ever differ (a non-square target, a
    reference encoded at another resolution) it would silently mis-shape or throw.
    Target-grid consumers call THIS; ``ctx["ha"]/["wa"]`` stay the anchor's.
    """
    return int(feat_tgt_deb.shape[-2]), int(feat_tgt_deb.shape[-1])


# ──────── Reference feature banks / ANN indices (target-independent) ────────

def build_bg_bank(feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor) -> torch.Tensor | None:
    """Concatenate background patches across references → (N_bg, C), or None.

    Empty-mask refs contribute all their patches; positive refs contribute only
    their mask==0 (background) patches. Target-independent, so the result (and a
    FAISS index over it) can be built once and reused across many targets.
    """
    S = feat_refs_deb.shape[1]
    C_feat = feat_refs_deb.shape[2]
    bg_feats = []
    for m in range(S):
        feat_m = feat_refs_deb[0, m]  # (C, Hs, Ws)
        Hs, Ws = feat_m.shape[1], feat_m.shape[2]
        if ref_masks[m].max() == 0:
            bg_feats.append(feat_m.reshape(C_feat, -1).T)  # (Hs*Ws, C)
        else:
            fg_mask_m = downsample_mask(ref_masks[m:m+1], Hs, Ws)  # (Hs, Ws) bool
            bg_patches = feat_m[:, ~fg_mask_m]  # (C, N_bg_m)
            if bg_patches.shape[1] > 0:
                bg_feats.append(bg_patches.T)  # (N_bg_m, C)
    return torch.cat(bg_feats, dim=0) if bg_feats else None


def build_fg_bank(feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor) -> torch.Tensor | None:
    """Concatenate FOREGROUND patches across references → (N_fg, C), or None.

    Mirror of build_bg_bank on the mask==1 side. Not used by the scoring rule
    itself — only by the INSID3_LOG diagnostic logger, which records each
    target's top-K similarities to both banks.
    """
    S = feat_refs_deb.shape[1]
    fg_feats = []
    for m in range(S):
        if ref_masks[m].max() == 0:
            continue  # empty mask: no foreground to contribute
        feat_m = feat_refs_deb[0, m]  # (C, Hs, Ws)
        Hs, Ws = feat_m.shape[1], feat_m.shape[2]
        fg_mask_m = downsample_mask(ref_masks[m:m+1], Hs, Ws)  # (Hs, Ws) bool
        fg_patches = feat_m[:, fg_mask_m]  # (C, N_fg_m)
        if fg_patches.shape[1] > 0:
            fg_feats.append(fg_patches.T)  # (N_fg_m, C)
    return torch.cat(fg_feats, dim=0) if fg_feats else None


def build_bg_ivf_index(feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor):
    """Build a GPU IVF-Flat index over the background bank (faiss contrastive)."""
    from utils.ann import build_ivf_index
    bg_bank = build_bg_bank(feat_refs_deb, ref_masks)
    return build_ivf_index(bg_bank) if bg_bank is not None else None


def build_ref_ivf_indices(feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor) -> list:
    """Build one GPU IVF-Flat index per non-empty reference (faiss backward matcher).

    Empty-mask references get a ``None`` placeholder (they never vote). Reusable
    across many targets since the reference side is target-independent.
    """
    from utils.ann import build_ivf_index
    indices = []
    S = feat_refs_deb.shape[1]
    for m in range(S):
        if ref_masks[m].max() == 0:
            indices.append(None)
            continue
        feat_ref_m = feat_refs_deb[0, m]  # (C, Hs, Ws)
        indices.append(build_ivf_index(feat_ref_m.reshape(feat_ref_m.shape[0], -1).T))
    return indices


# ──────── Strategy base + concrete candidate rules ────────

class CandidateStrategy(ABC):
    """Base class for candidate-patch localization. Holds a back-ref to the model.

    ``build_reference_context`` returns the target-independent ``ctx`` fragments
    the rule needs (default: none); ``locate`` returns the per-tile candidate mask
    from ``ctx`` (built by INSID3._build_reference_context / predict_mask).
    """

    def __init__(self, model):
        self.model = model

    def build_reference_context(self, feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor) -> dict:
        """Target-independent ctx fragments (``feat_refs_deb`` is (S, C, h, w))."""
        return {}

    @abstractmethod
    def locate(self, feat_tgt_deb: torch.Tensor, ctx: dict) -> torch.Tensor:
        """Return the (h, w) boolean candidate mask for one target tile."""
        ...


class VoteStrategy(CandidateStrategy):
    """Forward (prototype sim) + backward (majority-vote NN) matching."""

    def build_reference_context(self, feat_refs_deb, ref_masks):
        if self.model.backward_matcher == "faiss":
            return {"ref_indices": build_ref_ivf_indices(feat_refs_deb.unsqueeze(0), ref_masks)}
        return {}

    def locate(self, feat_tgt_deb, ctx):
        feat_refs_deb = ctx["feat_refs_deb"].unsqueeze(0)  # (1, S, C, ha, wa)
        h, w = target_grid_hw(feat_tgt_deb)  # target grid, not the anchor's
        return self._vote(
            feat_refs_deb, ctx["ref_masks"], feat_tgt_deb, ctx["ref_prototype"],
            h, w, ref_indices=ctx.get("ref_indices"),
        )

    def _vote(self, feat_refs_deb, ref_masks, feat_tgt_deb, ref_prototype, h, w, ref_indices=None):
        """Find candidate target patches via forward and backward matching.

        Args:
            feat_refs_deb: (1, S, C, h, w) debiased reference features.
            feat_tgt_deb:  (1, C, h, w) debiased target features.
            ref_indices:   optional prebuilt FAISS indices per reference (faiss mode);
                           when None they are built on the fly.
        """
        # Forward: positive similarity to aggregated reference prototype
        sim_fwd = torch.einsum('bchw,cd->bhw', feat_tgt_deb, ref_prototype).squeeze(0)
        forward_mask = sim_fwd > 0
        if forward_mask.sum() == 0:
            # quantile() rejects bf16 (autocast/amp_downstream), so compute it in fp32.
            forward_mask = sim_fwd > float(torch.quantile(sim_fwd.float(), 0.9))

        use_faiss = self.model.backward_matcher == "faiss"
        if use_faiss:
            from utils.ann import build_ivf_index, ivf_nearest
            tgt_flat = feat_tgt_deb[0].reshape(feat_tgt_deb.shape[1], -1).T  # (h*w, C)

        # Backward: majority-vote over nearest neighbours in each reference
        S = feat_refs_deb.shape[1]
        votes = torch.zeros((h, w), dtype=torch.int32, device=feat_tgt_deb.device)
        k = 0  # Number of references with a non-empty mask (i.e. that can cast a vote)
        for m in range(S):
            if ref_masks[m].max() == 0:
                continue  # Empty mask (negative example): cannot vote, excluded from threshold
            k += 1
            feat_ref_m = feat_refs_deb[0, m]  # (C, Hs, Ws)
            Hs, Ws = feat_ref_m.shape[1], feat_ref_m.shape[2]
            ref_mask_m = downsample_mask(ref_masks[m:m+1], Hs, Ws).squeeze(0)  # (Hs, Ws)

            if use_faiss:
                index = (ref_indices[m] if ref_indices is not None
                         else build_ivf_index(feat_ref_m.reshape(feat_ref_m.shape[0], -1).T))
                best_idx = ivf_nearest(index, tgt_flat).reshape(h, w)  # (h, w), may hold -1
                valid = best_idx >= 0
                rows = torch.zeros_like(best_idx)
                cols = torch.zeros_like(best_idx)
                rows[valid] = best_idx[valid] // Ws
                cols[valid] = best_idx[valid] % Ws
                vote_m = ref_mask_m[rows, cols].to(torch.int32)
                vote_m[~valid] = 0  # IVF misses cast no vote
                votes += vote_m
            else:
                # Exact: full cosine-similarity tensor, argmax over the reference grid
                sim0 = torch.einsum('chw,cxy->hwxy', feat_ref_m, feat_tgt_deb[0])  # (Hs, Ws, h, w)
                sim_t_to_r = sim0.permute(2, 3, 0, 1)  # (h, w, Hs, Ws)
                best_idx = sim_t_to_r.reshape(h, w, -1).argmax(dim=2)  # (h, w)
                rows = best_idx // Ws
                cols = best_idx % Ws
                votes += ref_mask_m[rows, cols].to(torch.int32)

        majority_thresh = math.ceil(k / 2)
        backward_mask = votes >= majority_thresh

        return forward_mask & backward_mask


class ContrastiveStrategy(CandidateStrategy):
    """Soft contrastive thresholding: S = sim_pos - beta*sim_bg."""

    def __init__(self, model):
        super().__init__(model)
        self._voting_method_logged = False

    def build_reference_context(self, feat_refs_deb, ref_masks):
        if self.model.backward_matcher == "faiss":
            return {"bg_index": build_bg_ivf_index(feat_refs_deb.unsqueeze(0), ref_masks)}
        return {}

    def locate(self, feat_tgt_deb, ctx):
        feat_refs_deb = ctx["feat_refs_deb"].unsqueeze(0)  # (1, S, C, ha, wa)
        h, w = target_grid_hw(feat_tgt_deb)  # target grid, not the anchor's
        return self._contrastive(
            feat_refs_deb, ctx["ref_masks"], feat_tgt_deb, ctx["ref_prototype"],
            h, w, bg_index=ctx.get("bg_index"),
        )

    def _contrastive(self, feat_refs_deb, ref_masks, feat_tgt_deb, ref_prototype, h, w, bg_index=None):
        """Find candidate target patches via soft contrastive thresholding.

        sim_final = sim_pos - bg_beta * sim_bg, thresholded at bg_gamma, where
        sim_bg is the mean similarity to the top-K nearest background patches.
        With backward_matcher == "faiss" the top-K search uses GPU IVF-Flat ANN
        instead of the brute-force matmul; bg_index, when supplied, is a prebuilt
        index over the (target-independent) background bank.
        """
        model = self.model
        sim_pos = torch.einsum('bchw,cd->bhw', feat_tgt_deb, ref_prototype).squeeze(0)  # (h, w)
        tgt_flat = feat_tgt_deb[0].reshape(feat_tgt_deb.shape[1], -1).T  # (h*w, C)

        log_on = insid3_logging.enabled()  # INSID3_LOG=1; default off → this if is the only cost
        topk_bg_log = None  # (T, ≥Kb) on-device, exact path only; faiss logs recompute exactly
        bg_bank = None

        if model.backward_matcher == "faiss":
            from utils.ann import ivf_topk_mean
            if bg_index is None:
                bg_index = build_bg_ivf_index(feat_refs_deb, ref_masks)
            if bg_index is not None:
                k = min(model.bg_top_k, bg_index.ntotal)
                sim_bg = ivf_topk_mean(bg_index, tgt_flat, k).reshape(h, w)
            else:
                sim_bg = torch.zeros_like(sim_pos)
        else:
            bg_bank = build_bg_bank(feat_refs_deb, ref_masks)  # (N_bg, C) or None
            if bg_bank is not None:
                k = min(model.bg_top_k, bg_bank.shape[0])
                if log_on:
                    # One topk over the same matmul keeps the decision's top-k and the
                    # logged top-32 literally the same tensor (values sorted desc, so
                    # [:, :k].mean equals the untouched path bit-for-bit).
                    k_keep = min(max(k, insid3_logging.TOP_K_LOG), bg_bank.shape[0])
                    topk_bg_log = (tgt_flat @ bg_bank.T).topk(k_keep, dim=1).values
                    sim_bg = topk_bg_log[:, :k].mean(dim=1).reshape(h, w)
                else:
                    sim_bg = (tgt_flat @ bg_bank.T).topk(k, dim=1).values.mean(dim=1).reshape(h, w)
            else:
                sim_bg = torch.zeros_like(sim_pos)

        if model.voting_method == "fixed":
            # Legacy HITL-tuned cutoff — byte-identical to the production path.
            sim_final = sim_pos - model.bg_beta * sim_bg
            candidate_mask = sim_final > model.bg_gamma
            if candidate_mask.sum() == 0:
                # quantile() rejects bf16 (autocast/amp_downstream), so compute it in fp32.
                candidate_mask = sim_final > float(torch.quantile(sim_final.float(), 0.9))
        else:
            # Unsupervised per-interaction threshold on S = sim_pos - sim_bg (no
            # bg_beta/bg_gamma). An empty mask is the CORRECT output for an absent
            # target, so we deliberately do NOT apply the 0.9-quantile fallback:
            # predict_mask already short-circuits on candidate_mask.sum()==0.
            s = (sim_pos - model.voting_bg_beta * sim_bg)
            candidate_mask, _thr = self._adaptive_threshold_mask(s)
            # One-time proof the adaptive path is actually driving the mask (not a
            # silent fall-through to 'fixed'). Logged once per model instance.
            if not self._voting_method_logged:
                self._voting_method_logged = True
                logger.info(
                    "INSID3 voting_method=%r active: adaptive threshold on "
                    "S=sim_pos-%.4f*sim_bg (thr=%.4f, %d/%d patches FG on first tile)",
                    model.voting_method, model.voting_bg_beta,
                    float(_thr) if np.isfinite(_thr) else float("inf"),
                    int(candidate_mask.sum()), int(candidate_mask.numel()),
                )

        if log_on:
            # Pure side effect: nothing below touches the returned mask.
            try:
                self._log_voting_diagnostics(
                    feat_refs_deb, ref_masks, tgt_flat, sim_pos, sim_bg,
                    topk_bg_log, bg_bank, bg_index,
                )
            except Exception:  # noqa: BLE001 — logging must never fail the request
                insid3_logging.logger.exception("insid3 voting-diagnostics capture failed")
        return candidate_mask

    def _adaptive_threshold_mask(self, s: torch.Tensor) -> tuple[torch.Tensor, float]:
        """Unsupervised per-interaction threshold on a score field ``s`` (shape (h, w)).

        Returns ``(candidate_mask, thr)``. No 0.9-quantile fallback is applied: an
        empty mask is the correct output for an absent target (predict_mask
        short-circuits on ``candidate_mask.sum() == 0``).
        """
        from models.adaptive_threshold import segment_scores
        mask_np, thr, _info = segment_scores(
            s.detach().float().cpu().numpy().reshape(-1), method=self.model.voting_method,
            gmm_offset=self.model.voting_gmm_offset)
        candidate_mask = torch.as_tensor(mask_np.reshape(s.shape), device=s.device)
        return candidate_mask, thr

    def _log_voting_diagnostics(
        self, feat_refs_deb, ref_masks, tgt_flat, sim_pos, sim_bg,
        topk_bg_log, bg_bank, bg_index,
    ) -> None:
        """INSID3_LOG capture for the contrastive rule (see insid3_logging).

        Per target patch (T = h*w): pos_sim as used for the decision, top-32
        similarities to the foreground and background banks (NaN-padded when a
        bank has fewer entries), the decision's avg-topK bg term (bg_sim_used,
        exact even under the faiss matcher where topk_bg_sims is recomputed
        brute-force), and label = -1 (no accepted mask exists at scoring time;
        attach later via insid3_logging.attach_label). Top-K selection stays
        on-device; only (T, 32) slices move to host.
        """
        import hashlib

        model = self.model
        K = insid3_logging.TOP_K_LOG
        T = tgt_flat.shape[0]

        if topk_bg_log is None:  # faiss decision path: log exact top-K brute-force
            if bg_bank is None:
                bg_bank = build_bg_bank(feat_refs_deb, ref_masks)
            if bg_bank is not None:
                topk_bg_log = (tgt_flat @ bg_bank.T).topk(min(K, bg_bank.shape[0]), dim=1).values

        fg_bank = build_fg_bank(feat_refs_deb, ref_masks)
        topk_fg_log = None
        if fg_bank is not None:
            topk_fg_log = (tgt_flat @ fg_bank.T).topk(min(K, fg_bank.shape[0]), dim=1).values

        def pad_k(vals: torch.Tensor | None) -> np.ndarray:
            out = np.full((T, K), np.nan, dtype=np.float32)
            if vals is not None:
                kv = min(K, vals.shape[1])
                out[:, :kv] = vals[:, :kv].detach().float().cpu().numpy()
            return out

        pos_np = sim_pos.detach().float().cpu().numpy().reshape(-1).astype(np.float32)
        arrays = {
            "pos_sim": pos_np,
            "topk_fg_sims": pad_k(topk_fg_log),
            "topk_bg_sims": pad_k(topk_bg_log),
            # No accepted mask exists at scoring time; -1 = unknown (see docstring).
            "label": np.full(T, -1, dtype=np.int8),
            # The exact avg-topK term the decision used (matters under faiss ANN).
            "bg_sim_used": sim_bg.detach().float().cpu().numpy().reshape(-1).astype(np.float32),
        }

        n_bg_pool = 0
        if bg_bank is not None:
            n_bg_pool = int(bg_bank.shape[0])
        elif bg_index is not None:
            n_bg_pool = int(bg_index.ntotal)

        S = feat_refs_deb.shape[1]
        n_valid = sum(int(ref_masks[m].max() > 0) for m in range(S))
        h, w = sim_pos.shape
        meta = {
            "interaction_id": insid3_logging.new_interaction_id(),
            "n_fg_refs_valid": n_valid,
            "n_fg_refs_total": int(S),
            "n_bg_pool": n_bg_pool,
            "feature_dim": int(tgt_flat.shape[1]),
            # Opaque content hash of the decision's pos_sim map — not a path/URL.
            "image_id": hashlib.sha1(pos_np.tobytes()).hexdigest()[:16],
            "gamma_used": float(model.bg_gamma),
            "beta_used": float(model.bg_beta),
            "gamma_bo": None if model.bg_gamma_bo is None else float(model.bg_gamma_bo),
            "beta_bo": None if model.bg_beta_bo is None else float(model.bg_beta_bo),
            # Extras for offline bookkeeping (supersets of the required schema).
            "n_targets": int(T),
            "feat_h": int(h),
            "feat_w": int(w),
            "kf_valid": 0 if fg_bank is None else min(K, int(fg_bank.shape[0])),
            "kb_valid": 0 if topk_bg_log is None else min(K, int(topk_bg_log.shape[1])),
            "bg_top_k_used": int(model.bg_top_k),
            "backward_matcher": model.backward_matcher,
        }
        insid3_logging.log_interaction(arrays, meta)


class HybridClusterTBSStrategy(CandidateStrategy):
    """Cluster-centroid positive match minus a shielded top-k background penalty,
    selected by the external GMM component-assignment rule."""

    def __init__(self, model):
        super().__init__(model)
        self._voting_method_logged = False

    def build_reference_context(self, feat_refs_deb, ref_masks):
        """Target-independent inputs for the hybrid_cluster_tbs candidate rule.

        Marshals the debiased reference features into the (support_features,
        support_mask, bg_bank) arrays the scorer's compute_scores expects. Built
        EXACTLY as the external reference does (insid3_hybrid_cluster_tbs_geojson
        ._install_feature_capture_hooks): support = fg_bank ++ bg_bank (foreground
        patches first, then background), support_mask = True over the fg block, and
        bg_bank = the same build_bg_bank pool. Same construction ⇒ identical
        clustering and scores. Also instantiates the scorer once so its
        per-reference caches persist across tiles. ``feat_refs_deb`` is (S, C, h, w).
        """
        feat_refs_deb5 = feat_refs_deb.unsqueeze(0)  # (1, S, C, h, w) for the bank builders
        C = feat_refs_deb.shape[1]
        device = feat_refs_deb.device

        def _prep(t):
            return t.detach().float() if t is not None else torch.zeros(
                (0, C), dtype=torch.float32, device=device)

        fg_t = _prep(build_fg_bank(feat_refs_deb5, ref_masks))
        bg_t = _prep(build_bg_bank(feat_refs_deb5, ref_masks))
        support_features = torch.cat([fg_t, bg_t], dim=0)  # (N_sup, C)
        support_mask = torch.cat([
            torch.ones(fg_t.shape[0], dtype=torch.bool, device=device),
            torch.zeros(bg_t.shape[0], dtype=torch.bool, device=device),
        ])
        bg_bank = bg_t  # (N_bg, C); a (0, C) tensor if the references have no background

        from utils.patch_scoring_strategies import HybridClusterTBSStrategy as _HybridClusterTBSScorer
        # amp_dtype='none': _candidate_mask already runs inside model._downstream_amp(), so
        # the enclosing autocast (if any) covers compute_scores — avoid a nested context.
        scorer = _HybridClusterTBSScorer(
            cluster_distance_threshold=self.model.cluster_distance_threshold, amp_dtype="none")
        return {"hct_support_features": support_features,
                "hct_support_mask": support_mask,
                "hct_bg_bank": bg_bank,
                "hct_strategy": scorer}

    def locate(self, feat_tgt_deb, ctx):
        """Find candidate target patches via the hybrid_cluster_tbs scoring rule.

        The per-patch score is ``positive_part - penalty_part`` from the scorer: the
        max cosine similarity of each target patch to the support cluster centroids,
        minus a beta-weighted, target-relevance-shielded top-k background penalty.
        Foreground patches are then selected by the SAME GMM component-assignment
        rule the external hybrid_cluster_tbs pipeline uses (``gmm_threshold.
        analyze_scores``: BIC-select k in {2,3,4}, hard-assign each patch to its
        most-responsible component, take the highest-mean component) so the native
        candidate mask matches that reference bit-for-bit. This is deliberately NOT
        the model's ``voting_method``/``bg_gamma`` machinery (which is contrastive-
        only). Scores are computed in fp32 — autocast disabled — to match the
        external path. The scorer instance and its (target-independent) support/
        background banks were precomputed once in ``build_reference_context``.
        """
        model = self.model
        bg_bank = ctx.get("hct_bg_bank")
        if bg_bank is None or bg_bank.shape[0] == 0:
            raise ValueError(
                "hybrid_cluster_tbs requires background reference patches, but the "
                "background bank is empty (references contain no mask==0 region).")
        C = ctx["C"]
        h, w = target_grid_hw(feat_tgt_deb)  # target grid, not the anchor's
        scorer = ctx["hct_strategy"]
        query = feat_tgt_deb[0].reshape(C, -1).T  # (h*w, C), on-device torch tensor
        # fp32 to match the external reference (its compute_scores runs outside any
        # autocast on .float() features); bf16 here would perturb borderline patches.
        with torch.autocast(device_type="cuda", enabled=False):
            scores = scorer.compute_scores(
                query, ctx["hct_support_features"], ctx["hct_support_mask"], bg_bank,
                model.bg_beta, model.bg_top_k, model.shield_lambda, model.penalty_power,
                hybrid_alpha=getattr(model, "hybrid_alpha", 0.0),
            )
        from utils.gmm_threshold import analyze_scores
        s = scores.detach().to(torch.float64).cpu().numpy().ravel()
        # spatial_shape=(h, w) turns on the pre-GMM 3x3 median smoothing (see
        # ANALYZE_SCORES_SMOOTH): within-mode noise is averaged away, at the
        # cost of pulling patches near a real score boundary toward whichever
        # side is locally more common; the min_score floor + GMM assignment
        # are what gate the final selection. model.hybrid_cluster_tbs_smooth lets a
        # config opt out and fit/select on the raw (unsmoothed) score grid instead.
        analysis = analyze_scores(
            s, spatial_shape=(h, w),
            smooth=getattr(model, "hybrid_cluster_tbs_smooth", True),
        )
        selected = (analysis["selected"] if analysis is not None
                    else np.zeros(h * w, dtype=bool))
        candidate_mask = torch.as_tensor(
            selected.reshape(h, w), dtype=torch.bool, device=feat_tgt_deb.device)
        # One-time proof the native hybrid_cluster_tbs path is driving the mask.
        if not self._voting_method_logged:
            self._voting_method_logged = True
            logger.info(
                "INSID3 candidate_method='hybrid_cluster_tbs' active: score="
                "positive_part-penalty_part (beta=%.4f, k=%d), GMM component-assignment "
                "selection (analyze_scores ks=(2,3,4)): %d/%d patches FG on first tile",
                model.bg_beta, model.bg_top_k,
                int(candidate_mask.sum()), int(candidate_mask.numel()),
            )
        return candidate_mask


class SpatialTrapStrategy(CandidateStrategy):
    """Keep target patches whose unpenalized NN over the whole reference image
    lands inside the purified reference mask."""

    def __init__(self, model):
        super().__init__(model)
        self._spatial_trap_logged = False

    def locate(self, feat_tgt_deb, ctx):
        """Phase 2 (Spatial Trap): keep target patches whose unpenalized nearest
        neighbor over the WHOLE reference image lands inside the purified mask.

        For each target patch i, NN(i) = argmax_j <F_tgt_i, F_ref_j> over every
        reference patch j in Omega (a plain cosine argmax — no background penalty).
        A patch survives only if its single best reference match falls on a
        purified-cluster patch, so a road patch whose best match is a *reference*
        road (outside the purified target) is dropped even when it weakly resembles
        the target. Downstream, ``_seed_and_aggregate`` forms the candidate clusters
        C_cand from the target clusters these retained patches intersect
        (``candidate_mask & (cluster_labels >= 0)``), so no extra work is needed here.
        The purified anchors (``ref_flat``, ``purified_in_ref``) were precomputed once
        in ``_build_reference_context``.
        """
        C = ctx["C"]
        h, w = target_grid_hw(feat_tgt_deb)  # target grid, not the anchor's
        ref_flat = ctx["ref_flat"]                # (N_ref, C), L2-normalized
        purified_in_ref = ctx["purified_in_ref"]  # (N_ref,) bool
        tgt = F.normalize(feat_tgt_deb[0].reshape(C, -1).T, p=2, dim=1)  # (h*w, C)
        # Chunk the (h*w, N_ref) similarity so peak memory stays bounded on large refs.
        nn_idx = torch.empty(tgt.shape[0], dtype=torch.long, device=tgt.device)
        chunk = 4096
        for start in range(0, tgt.shape[0], chunk):
            sims = tgt[start:start + chunk] @ ref_flat.T  # (chunk, N_ref)
            nn_idx[start:start + chunk] = sims.argmax(dim=1)
        retained = purified_in_ref[nn_idx]  # (h*w,) bool
        if not self._spatial_trap_logged:
            self._spatial_trap_logged = True
            logger.info(
                "INSID3 candidate_method='spatial_trap' active: %d/%d target patches "
                "NN-trapped inside the purified reference mask (|purified ref patches|=%d)",
                int(retained.sum()), int(retained.numel()), int(purified_in_ref.sum()),
            )
        return retained.reshape(h, w)


# ──────── Factory ────────

VALID_CANDIDATE_METHODS = ("vote", "contrastive", "hybrid_cluster_tbs", "spatial_trap")

_REGISTRY = {
    "vote": VoteStrategy,
    "contrastive": ContrastiveStrategy,
    "hybrid_cluster_tbs": HybridClusterTBSStrategy,
    "spatial_trap": SpatialTrapStrategy,
}


def build_candidate_strategy(method: str, model) -> CandidateStrategy:
    """Construct the candidate-localization strategy for ``method`` (dict factory)."""
    if method not in _REGISTRY:
        raise ValueError(
            f"candidate_method must be one of {list(VALID_CANDIDATE_METHODS)}, got {method!r}")
    return _REGISTRY[method](model)
