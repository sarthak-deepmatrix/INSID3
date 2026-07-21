"""INSID3: In-context segmentation with a frozen DINOv3 encoder."""

from __future__ import annotations

import os
import contextlib
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from PIL import Image

# Optional per-phase timing. profiling lives in the *project* utils (merged onto this
# package's path by segment_pipeline); absent when INSID3 runs standalone → no-op.
try:
    from utils import profiling as _prof
except Exception:  # noqa: BLE001
    _prof = None


def _phase(name: str, device: bool = True):
    """Time a pipeline step into the profiler's phase breakdown (no-op if unavailable)."""
    return _prof.phase(name, device=device) if _prof is not None else contextlib.nullcontext()

from utils.clustering import (
    agglomerative_clustering,
    cosine_distance_cpu,
    submit_linkage,
    compute_cluster_prototypes,
    compute_ref_prototype,
    compute_purified_reference,
)
from utils.data import build_transform, downsample_mask, load_image, load_mask
from utils.keypoints import kernel_softargmax_get_matches_logits, rescale_points
from utils.refinement import upsample_mask, init_crf, crf_refine
from utils.candidate_strategies import (
    build_candidate_strategy, VALID_CANDIDATE_METHODS, build_bg_bank, target_grid_hw,
)
from utils.seed_strategies import build_seed_strategy, VALID_SEED_METHODS, VALID_SK_FUSION_METHODS

logger = logging.getLogger(__name__)

# Encoder input normalization presets. "sat" is tuned for satellite imagery
# (the DINOv3 sat493m pretraining distribution); "imagenet" matches the standard
# timm/ImageNet statistics.
NORMALIZATION_PRESETS = {
    "sat": {"mean": [0.430, 0.411, 0.296], "std": [0.213, 0.156, 0.143]},
    "imagenet": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
}


class INSID3(nn.Module):
    """Training-free in-context segmentation using a frozen DINOv3 encoder."""

    def __init__(
        self,
        encoder: nn.Module,
        image_size: int = 1024,
        svd_components: int = 500,
        target_cluster_distance_threshold: float = 0.6,
        merge_threshold: float = 0.2,
        mask_refiner: str = "bilinear",
        resize_to_orig_size: bool = True,
        nearest_mask_upsample: bool = True,
        device: str = "cuda",
        candidate_method: str = "vote",
        bg_beta: float = 0.30,
        bg_gamma: float = 0.45,
        bg_top_k: int = 10,
        voting_method: str = "fixed",
        voting_bg_beta: float = 1.0,
        voting_gmm_offset: float | None = None,
        cluster_distance_threshold: float = 0.3,
        seed_method: str = "cross_sim_argmax",
        sk_fusion_method: str = "additive",
        shield_lambda: float = 1.0,
        purify_min_population: float = 0.05,
        purify_distance_threshold: float = 0.3,
        penalty_power: float = 1.0,
        hybrid_alpha: float = 0.0,
        hybrid_cluster_tbs_smooth: bool = True,
        amp_dtype: str = "none",
        backward_matcher: str = "exact",
        cluster_workers: int = 0,
        amp_downstream: bool = False,
        normalization: str = "sat",
    ):
        super().__init__()
        self.encoder = encoder
        self.device = device
        # Input normalization stats fed to the frozen encoder. "sat" matches the
        # sat493m satellite pretraining distribution (default); "imagenet" uses the
        # standard timm stats. Used by _build_positional_basis' noise probe.
        try:
            self._norm_stats = NORMALIZATION_PRESETS[normalization]
        except KeyError:
            raise ValueError(
                f"normalization must be one of {sorted(NORMALIZATION_PRESETS)}, "
                f"got {normalization!r}")
        self.normalization = normalization
        # Threads used to parallelize the per-tile agglomerative-linkage step across a
        # batch in segment_batch. scipy's linkage is CPU-bound and releases the GIL, so a
        # pool runs many tiles' linkages concurrently, hiding the clustering stall behind
        # the GPU. 0 = auto (min(batch, cpu_count)); 1 = serial.
        self._cluster_workers = cluster_workers
        # bf16 autocast for the encoder forward only; features are recast to fp32 so
        # all downstream matching/clustering/SVD math is numerically unchanged.
        self._amp_dtype = torch.bfloat16 if amp_dtype == "bf16" else None
        # Optional bf16 autocast for the POST-encode matmuls (candidate + finalize), the
        # two remaining GPU poles. A speed/accuracy trade-off: it perturbs the candidate
        # threshold slightly, which the bg_beta/bg_gamma tuner absorbs. Clustering distance
        # is deliberately kept fp32 by callers so cluster labels don't shift discretely.
        # Mutable so the preview app can toggle it live (like bg_beta) without a rebuild.
        self._amp_downstream = bool(amp_downstream)
        self.image_size = image_size
        self.svd_components = svd_components
        self.target_cluster_distance_threshold = target_cluster_distance_threshold
        self.merge_threshold = merge_threshold
        self.mask_refiner = mask_refiner
        self.resize_to_orig_size = resize_to_orig_size
        # Mask upsampling interpolation for _finalize_mask. "nearest" (default) keeps
        # the hard patch-block boundaries, avoiding the interpolation blur / fine-detail
        # loss; "bilinear" (legacy) smooths then re-binarizes at 0.5.
        self.mask_upsample_mode = "nearest" if nearest_mask_upsample else "bilinear"
        # Candidate-patch localization is a pluggable strategy (utils.candidate_strategies):
        # build_candidate_strategy validates candidate_method and dispatches vote /
        # contrastive / hybrid_cluster_tbs / spatial_trap. The strategy holds a back-ref to
        # self and reads live-tunable config (bg_beta/bg_gamma/voting_method/...) at call time.
        if candidate_method not in VALID_CANDIDATE_METHODS:
            raise ValueError(
                f"candidate_method must be one of {list(VALID_CANDIDATE_METHODS)}, "
                f"got {candidate_method!r}")
        self.candidate_method = candidate_method
        self._candidate_strategy = build_candidate_strategy(candidate_method, self)
        # Seed selection / cluster aggregation is a pluggable strategy (Phase 4;
        # utils.seed_strategies). "cross_sim_argmax" is the legacy path (argmax cross-sim
        # to ref_prototype + area-weighted merge, byte-identical to prod). "star"/
        # "multi_anchor" use the asymmetric s^cross_k (positive = max over purified
        # valid_centroids; penalty = global_mean shield, λ-discounted).
        if seed_method not in VALID_SEED_METHODS:
            raise ValueError(
                f"seed_method must be one of {list(VALID_SEED_METHODS)}, got {seed_method!r}")
        self.seed_method = seed_method
        self._seed_strategy = build_seed_strategy(seed_method, self)
        # star/multi_anchor Phase-4 final combined score S_k = fuse(s_patch, s_intra):
        # "additive" (default) = (1-OMEGA)*s_patch + OMEGA*s_intra on the raw (unclamped)
        # s_patch; "multiplicative" = the historical max(0, s_patch)*s_intra AND-gate.
        # See utils/seed_strategies.py's module docstring for the full rationale.
        if sk_fusion_method not in VALID_SK_FUSION_METHODS:
            raise ValueError(
                f"sk_fusion_method must be one of {list(VALID_SK_FUSION_METHODS)}, "
                f"got {sk_fusion_method!r}")
        self.sk_fusion_method = sk_fusion_method
        # λ shield discount for the relevance-shielded background penalty, shared by
        # hybrid_cluster_tbs (its centroid shield) and the star/multi_anchor seed s^cross
        # penalty (its global_mean shield): ReLU(bg_sim - λ*shield). 1.0 = original behavior.
        self.shield_lambda = shield_lambda
        # [purification] min in-mask cluster population weight to survive, and the cosine-
        # distance cutoff for that clustering (Phase 1, compute_purified_reference).
        self.purify_min_population = purify_min_population
        self.purify_distance_threshold = purify_distance_threshold
        # NOTE: seed-set / Phase-4 aggregation thresholds are no longer fixed config
        # (removed seed_score_threshold / seed_alpha) -- star/multi_anchor now fit a
        # dual 1D GMM per tile on s^cross_k / S_k directly. See utils/seed_strategies.py.
        # Exponent on the aggregated shielded-top-k background penalty, shared by the
        # hybrid_cluster_tbs candidate scorer and the star/multi_anchor seed s_patch:
        # penalty = beta * (agg_k ReLU(bg_sim - λ*shield))^penalty_power. 1.0 = original
        # behavior; >1 sharpens the penalty so weakly-shielded background is suppressed harder.
        self.penalty_power = penalty_power
        # hybrid_cluster_tbs only: geometric-mean blend weight for positive_part_hybrid =
        # positive_part^(1-hybrid_alpha) * sim_global^hybrid_alpha (see
        # utils.patch_scoring_strategies.blended_positive_part). 0.0 = off (unchanged
        # multi-modal-only positive_part).
        self.hybrid_alpha = hybrid_alpha
        # hybrid_cluster_tbs only: pre-GMM 3x3 median smoothing of the per-patch score
        # grid before analyze_scores() fits/thresholds it (see gmm_threshold.
        # ANALYZE_SCORES_SMOOTH). True = default (matches the external hybrid_cluster_tbs
        # reference pipeline); False skips the filter and fits/selects on raw scores.
        self.hybrid_cluster_tbs_smooth = hybrid_cluster_tbs_smooth
        self.bg_beta = bg_beta
        self.bg_gamma = bg_gamma
        self.bg_top_k = bg_top_k
        # Thresholding strategy for the contrastive score S = sim_pos - sim_bg.
        # "fixed" = legacy bg_gamma cutoff (byte-identical to prod); the adaptive
        # values (auto/gmm/triangle/kde/ki/otsu) are dispatched via
        # adaptive_threshold.segment_scores. Mutable so the preview app can toggle
        # it live like bg_beta/bg_gamma without a rebuild.
        from models.adaptive_threshold import VALID_METHODS as _ADAPTIVE_METHODS
        _voting_methods = ("fixed", *_ADAPTIVE_METHODS)
        if voting_method not in _voting_methods:
            raise ValueError(
                f"voting_method must be one of {list(_voting_methods)}, got {voting_method!r}")
        self.voting_method = voting_method
        # Multiplier on sim_bg inside the adaptive S = sim_pos - voting_bg_beta*sim_bg
        # calc (voting_method != "fixed"). Defaults to 1.0 so existing adaptive runs
        # are byte-identical; set != 1.0 only to experiment with bg suppression strength
        # independent of the "fixed" path's bg_beta/bg_gamma.
        self.voting_bg_beta = voting_bg_beta
        # Overrides adaptive_threshold.GMM_CAL_OFFSET for voting_method="gmm_calibrated"
        # only, without touching the module global (None = use its default -0.025).
        self.voting_gmm_offset = voting_gmm_offset
        # [hybrid_cluster_tbs] cosine-distance cutoff for agglomerating the support
        # patches into positive-anchor centroids (passed to HybridClusterTBSStrategy).
        self.cluster_distance_threshold = cluster_distance_threshold
        # HITL-BO-tuned optima for the current interaction, if any. The tuning
        # harness may set these before segmenting; they are only read by the
        # INSID3_LOG diagnostic logger (written as gamma_bo/beta_bo, else null).
        self.bg_gamma_bo: float | None = None
        self.bg_beta_bo: float | None = None
        if backward_matcher not in ("exact", "faiss"):
            raise ValueError(f"backward_matcher must be 'exact' or 'faiss', got {backward_matcher!r}")
        self.backward_matcher = backward_matcher

        self.positional_basis = self._build_positional_basis(self.device)

        if mask_refiner == 'crf':
            self._crf, self._crf_band_px, self._crf_p_core = init_crf(image_size, self.device)

        self._transform = build_transform(image_size, self._norm_stats["mean"], self._norm_stats["std"])
        self.reset_state()

    def reset_state(self) -> None:
        """Clear cached reference/target inputs and their original sizes."""
        self._ref_images = None
        self._ref_masks = None
        self._tgt_image = None
        self._orig_tgt_size = None
        self._orig_ref_size = None

    # ──────── State setup ────────

    def set_reference(self, image: str | Image.Image | torch.Tensor,
                      mask: str | Image.Image | torch.Tensor | None = None) -> None:
        """Set reference image and optional mask from file paths, PIL Images, or tensors.

        Args:
            image: path (str), PIL Image, or tensor (*,C,H,W) normalized as the model expects.
            mask: path (str), PIL Image, tensor (*, H, W), or None for matching-only use.
        """
        img_tensor, self._orig_ref_size = load_image(image, self._transform, self.device)

        mask_tensor = None
        if mask is not None:
            mask_tensor = load_mask(mask, self.image_size, self.device)

        if self._ref_images is None:
            self._ref_images = img_tensor
            self._ref_masks = mask_tensor
        else:
            self._ref_images = torch.cat([self._ref_images, img_tensor], dim=0)
            self._ref_masks = torch.cat([self._ref_masks, mask_tensor], dim=0)

    def set_target(self, image: str | Image.Image | torch.Tensor) -> None:
        """Set target image from a file path, PIL Image, or tensor."""
        img_tensor, self._orig_tgt_size = load_image(image, self._transform, self.device)
        self._tgt_image = img_tensor

    # ──────── Public API ────────

    def segment(self) -> torch.Tensor:
        """Run prediction using previously set reference(s) and target.

        Returns:
            pred_mask: (H, W) boolean mask.
        """
        if self._ref_images is None or self._ref_masks is None or self._tgt_image is None:
            raise RuntimeError('segment() requires reference image(s), reference mask(s), and a target image.')
        pred = self.predict_mask(self._ref_images, self._ref_masks, self._tgt_image)

        self.reset_state()
        return pred

    @torch.no_grad()
    def segment_batch(self, targets: list, batch_size: int = 8) -> list:
        """Segment many targets, reusing one reference encoding and batching the encoder.

        References must already be set via set_reference(). Versus calling segment() per
        tile, this (a) encodes the references ONCE instead of re-encoding them for every
        target and (b) runs the encoder over `batch_size` target tiles per forward — both
        large GPU savings. Per-target post-processing is the same code as predict_mask, so
        results match the single-tile path (modulo float nondeterminism from batch size).

        Args:
            targets: list of target images (paths, PIL Images, or tensors).
            batch_size: number of target tiles encoded per forward.
        Returns:
            list of (H, W) masks, one per target, in input order.
        """
        if self._ref_images is None or self._ref_masks is None:
            raise RuntimeError('segment_batch() requires reference image(s) and mask(s).')
        ctx = self._build_reference_context(self._ref_images, self._ref_masks)

        masks = []
        bs = max(1, batch_size)
        for start in range(0, len(targets), bs):
            chunk = targets[start:start + bs]
            state = self._encode_chunk(chunk, ctx)             # Phase 1 (GPU)
            handle = self._submit_chunk_clustering(state, bs)  # Phase 2 (pool, blocks below)
            masks.extend(self._finalize_chunk(state, handle, ctx))  # Phase 3 (GPU)
        self.reset_state()
        return masks

    def segment_stream(self, chunk_iter, ctx: dict, pipeline_depth: int = 2, batch_size: int = 8):
        """Pipelined segmentation: overlap the cluster pool with the GPU encode (Tier 2).

        ``chunk_iter`` yields lists of target images (one chunk each, already decoded by the
        caller — typically a threaded prefetch). For each chunk this encodes on the GPU and
        *submits* its linkages to the pool without blocking, then finalizes an earlier chunk
        whose linkages have been running on the pool meanwhile. So the GPU encode of chunk
        N+depth overlaps the clustering of chunk N. ``pipeline_depth`` chunks are kept
        in flight (GPU feature buffers ~ depth × batch); 1 = minimal overlap, higher lets the
        GPU run further ahead to keep the pool saturated. References must be set; ``ctx`` is
        from ``_build_reference_context``. Yields (chunk, masks) per input chunk, in order.

        ``with torch.no_grad()`` is used (not the decorator) because a decorator only wraps
        generator *creation*, not iteration across yields.
        """
        from collections import deque
        depth = max(1, pipeline_depth)
        inflight: deque = deque()
        with torch.no_grad():
            for chunk in chunk_iter:
                state = self._encode_chunk(chunk, ctx)                     # Phase 1 (GPU)
                state["_handle"] = self._submit_chunk_clustering(state, batch_size)  # Phase 2
                inflight.append(state)
                if len(inflight) > depth:
                    done = inflight.popleft()
                    yield done["targets"], self._finalize_chunk(done, done["_handle"], ctx)
            while inflight:
                done = inflight.popleft()
                yield done["targets"], self._finalize_chunk(done, done["_handle"], ctx)

    # ──────── Batched/pipelined phases (shared) ────────

    def _encode_chunk(self, targets: list, ctx: dict) -> dict:
        """Phase 1 (GPU): encode a chunk, locate candidates, pull cosine distances to host.

        Returns a state dict carried to clustering + finalize. The encoder forward and the
        per-tile distance matmuls are the GPU's only work for this chunk.
        """
        C = ctx["C"]
        with _phase("load"):
            tens, sizes = [], []
            for t in targets:
                img_t, size = load_image(t, self._transform, self.device)  # (1, C, H, W)
                tens.append(img_t)
                sizes.append(size)
            x = torch.cat(tens, dim=0)                                     # (n, C, H, W)
        with _phase("encode"):                                            # feature extraction (GPU)
            feats = F.normalize(self._extract_features_2d(x), p=2, dim=1)  # (n, C, h, w)
            feats_deb = self._debias_2d(feats)

        n_chunk = len(tens)
        with _phase("candidate"), self._downstream_amp():                 # forward/backward match
            cand_masks = [self._candidate_mask(feats_deb[i:i + 1], ctx) for i in range(n_chunk)]
        with _phase("distance"):                                          # cosine matrix + H2D copy
            dists, ns, to_cluster = [None] * n_chunk, [0] * n_chunk, []
            for i in range(n_chunk):
                if cand_masks[i].sum() == 0:
                    continue  # no candidates → no clustering needed (finalized empty below)
                # Debiased features: partition target clusters on the positionally-debiased
                # space (matches predict_mask / _segment_with_context), not the raw space.
                feat_flat = feats_deb[i].reshape(C, -1).permute(1, 0)
                dists[i], ns[i] = cosine_distance_cpu(feat_flat)
                to_cluster.append(i)
        return {"targets": targets, "tensors": tens, "sizes": sizes,
                "feats": feats, "feats_deb": feats_deb, "cand_masks": cand_masks,
                "dists": dists, "ns": ns, "to_cluster": to_cluster}

    def _submit_chunk_clustering(self, state: dict, batch_size: int):
        """Phase 2: dispatch the chunk's linkages to the pool; returns a LinkageHandle.

        scipy linkage holds the GIL, so the tiles cluster in separate processes — the step
        that stalled the GPU once per tile is spread across cores. The handle defers the
        blocking ``.result()`` to finalize time so the caller can encode ahead meanwhile.
        """
        workers = self._cluster_workers or min(max(1, batch_size), os.cpu_count() or 1)
        sub = [(state["dists"][i], state["ns"][i]) for i in state["to_cluster"]]
        with _phase("cluster_submit", device=False):  # parent-side condense + dispatch
            return submit_linkage(sub, self.target_cluster_distance_threshold, workers)

    def _finalize_chunk(self, state: dict, handle, ctx: dict) -> list:
        """Phase 3 (GPU): resolve labels, then prototypes + aggregation + finalize per tile."""
        with _phase("cluster_wait", device=False):  # block on the pool (CPU long pole)
            labels_np = dict(zip(state["to_cluster"], handle.result()))
        feats, feats_deb = state["feats"], state["feats_deb"]
        cand_masks, tensors, sizes = state["cand_masks"], state["tensors"], state["sizes"]
        _, _, h, w = feats_deb.shape
        masks = []
        with _phase("finalize"), self._downstream_amp():  # prototypes + aggregation + upsample (GPU)
            for i in range(len(tensors)):
                self._orig_tgt_size = sizes[i]  # _finalize_mask resizes to the per-target size
                if cand_masks[i].sum() == 0:
                    masks.append(self._finalize_mask(cand_masks[i], tensors[i]))
                    continue
                cluster_labels = torch.from_numpy(labels_np[i]).long().to(self.device).reshape(h, w)
                masks.append(self._aggregate_with_labels(
                    feats[i:i + 1], feats_deb[i:i + 1], tensors[i], ctx, cand_masks[i], cluster_labels
                ))
        return masks

    def build_reference_context(self) -> dict:
        """Public: encode the already-set references once for use with segment_stream."""
        if self._ref_images is None or self._ref_masks is None:
            raise RuntimeError('build_reference_context() requires reference image(s) and mask(s).')
        return self._build_reference_context(self._ref_images, self._ref_masks)

    def match(self, src_kps: torch.Tensor, use_debiased: bool = True) -> torch.Tensor:
        """Match source keypoints using previously set reference and target.
        
        Returns:
            pred_kps: (N, 2) predicted keypoint coordinates in the target image.
        """
        if self._ref_images is None or self._tgt_image is None:
            raise RuntimeError('match() requires a reference image and a target image.')
        pred = self.predict_keypoint(self._ref_images, src_kps, self._tgt_image, use_debiased=use_debiased)

        self.reset_state()
        return pred
    
    # ──────── Inference: segmentation ────────

    @torch.no_grad()
    def predict_mask(self, ref_images: torch.Tensor, ref_masks: torch.Tensor, tgt_image: torch.Tensor) -> torch.Tensor:
        """Segment the target image given reference image(s) and mask(s).

        Args:
            ref_images: (S, C, H, W) reference image(s).
            ref_masks:  (S, H, W) binary reference mask(s).
            tgt_image:  (1, C, H, W) target image.

        Returns:
            pred_mask: (H, W) boolean mask.
        """
        S = ref_images.shape[0]
        imgs = torch.cat([ref_images, tgt_image], dim=0).unsqueeze(0)

        # Feature extraction
        fmaps = self._extract_features(imgs)
        fmaps_norm = F.normalize(fmaps, p=2, dim=2)
        _, _, C, h, w = fmaps_norm.shape

        ref_masks = ref_masks.unsqueeze(1)
        feat_tgt = fmaps_norm[:, S]

        # Positional debiasing
        fmaps_debiased = self._debias_features(fmaps_norm)
        feat_refs_deb = fmaps_debiased[:, :S]
        feat_tgt_deb = fmaps_debiased[:, S]

        # Reference prototype (averaged across shots)
        ref_prototype = compute_ref_prototype(feat_refs_deb[0], ref_masks)

        # Phase 1 purification anchors (needed by spatial_trap and/or star/multi_anchor).
        purif: dict = {}
        seed_bg_bank = None
        if self._needs_purification():
            purif = compute_purified_reference(
                feat_refs_deb[0], ref_masks, self.purify_min_population, self.purify_distance_threshold)
            seed_bg_bank = build_bg_bank(feat_refs_deb, ref_masks)

        # Candidate localization — same strategy dispatch as the batched path
        # (_candidate_mask), so the single-tile and batched paths agree for every
        # candidate_method (incl. hybrid_cluster_tbs). ctx mirrors the batched
        # _build_reference_context: feat_refs_deb stored as (S, C, h, w).
        ctx = {"C": C, "h": h, "w": w,
               "feat_refs_deb": feat_refs_deb[0], "ref_masks": ref_masks,
               "ref_prototype": ref_prototype, **purif}
        ctx.update(self._candidate_strategy.build_reference_context(feat_refs_deb[0], ref_masks))
        candidate_mask = self._candidate_strategy.locate(feat_tgt_deb, ctx)
        if candidate_mask.sum() == 0:
            return self._finalize_mask(candidate_mask, tgt_image)

        # Fine-grained clustering (debiased features -- see _segment_with_context)
        feat_tgt_deb_flat = feat_tgt_deb[0].reshape(C, -1).permute(1, 0)
        cluster_labels = agglomerative_clustering(feat_tgt_deb_flat, self.target_cluster_distance_threshold).reshape(h, w)
        K = int(cluster_labels.max().item()) + 1

        cluster_protos = compute_cluster_prototypes(
            feat_tgt_deb_flat, cluster_labels.view(-1), K
        )

        # Seed selection and cluster aggregation
        pred_mask = self._seed_and_aggregate(
            candidate_mask, cluster_labels, cluster_protos, K,
            ref_prototype, feat_tgt, feat_tgt_deb, h, w,
            valid_centroids=purif.get("valid_centroids"),
            global_mean=purif.get("global_mean"),
            seed_bg_bank=seed_bg_bank,
        )

        return self._finalize_mask(pred_mask, tgt_image)

    # ──────── Inference: semantic correspondence ────────

    @torch.no_grad()
    def predict_keypoint(self, ref_image: torch.Tensor, ref_kps: torch.Tensor, tgt_image: torch.Tensor, use_debiased: bool = False) -> torch.Tensor:
        """Predict target keypoints given a reference image and keypoints.

        Args:
            ref_image: (1, C, H, W) reference image.
            ref_kps: (K, 2) reference keypoints in original reference-image pixels.
            tgt_image: (1, C, H, W) target image.
            use_debiased: Whether to use debiased features for matching.

        Returns:
            pred_keypoints: (K, 2) predicted target keypoints in original target-image pixels.
        """

        if not isinstance(ref_kps, torch.Tensor):
            ref_kps = torch.tensor(ref_kps, dtype=torch.float32, device=tgt_image.device)
        else:
            ref_kps = ref_kps.to(tgt_image.device).float()

        imgs = torch.cat([ref_image, tgt_image], dim=0).unsqueeze(0)
        fmaps_norm = F.normalize(self._extract_features(imgs), p=2, dim=2)
        if use_debiased:
            fmaps_norm = self._debias_features(fmaps_norm)

        feat_ref = fmaps_norm[0, 0]
        feat_tgt = fmaps_norm[0, 1]
        _, h, w = feat_ref.shape

        src_kps_feat = rescale_points(ref_kps, self._orig_ref_size, (h, w))
        src_xy = src_kps_feat.round().long()
        src_x = src_xy[..., 0].clamp_(0, w - 1)
        src_y = src_xy[..., 1].clamp_(0, h - 1)
        src_desc = feat_ref[:, src_y, src_x].transpose(0, 1)
        sim_map = (src_desc @ feat_tgt.flatten(1)).view(1, -1, h, w)
        matches = kernel_softargmax_get_matches_logits(sim_map, 0.04, 7)
        return rescale_points(matches, (h, w), self._orig_tgt_size)[0]
    
    # ──────── Feature extraction ────────

    def _downstream_amp(self):
        """Optional bf16 autocast for the post-encode candidate + finalize matmuls.

        A speed/accuracy trade-off toggled via ``self._amp_downstream`` (no-op on CPU).
        Clustering distance is left fp32 by callers, so only the matching/aggregation
        matmuls run bf16; the small candidate-threshold drift is absorbed by the
        bg_beta/bg_gamma tuner. Returns a nullcontext when disabled.
        """
        if self._amp_downstream and str(self.device).startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Single encoder entry point. Runs get_intermediate_layers under optional
        bf16 autocast and returns fp32 features so downstream math stays fp32."""
        if self._amp_dtype is not None and x.is_cuda:
            with torch.autocast("cuda", dtype=self._amp_dtype):
                out = self.encoder.get_intermediate_layers(x, n=1, reshape=True)[0]
            return out.float()
        return self.encoder.get_intermediate_layers(x, n=1, reshape=True)[0]

    def _extract_features(self, imgs: torch.Tensor) -> torch.Tensor:
        B, T = imgs.shape[:2]
        x = einops.rearrange(imgs, 'b t c h w -> (b t) c h w')
        fmaps = self._encode(x)
        return einops.rearrange(fmaps, '(b t) c h w -> b t c h w', b=B)

    def _extract_features_2d(self, imgs: torch.Tensor) -> torch.Tensor:
        """Encoder feature map for a plain (N, C, H, W) batch → (N, C, h, w)."""
        return self._encode(imgs)

    def _debias_2d(self, fmaps_norm: torch.Tensor) -> torch.Tensor:
        """Positional debiasing for (N, C, h, w) features (reuses _debias_features)."""
        return self._debias_features(fmaps_norm.unsqueeze(1))[:, 0]

    # ──────── Batched inference (shared with segment_batch) ────────

    def _build_reference_context(self, ref_images: torch.Tensor, ref_masks: torch.Tensor) -> dict:
        """Encode references once and precompute the target-independent quantities.

        Mirrors the reference side of predict_mask so the batched path reuses identical
        math: the debiased reference features, downsampling-ready masks, and the
        averaged foreground prototype.
        """
        feat_refs = F.normalize(self._extract_features_2d(ref_images), p=2, dim=1)  # (S, C, ha, wa)
        feat_refs_deb = self._debias_2d(feat_refs)
        S, C, ha, wa = feat_refs_deb.shape
        ref_masks = ref_masks.unsqueeze(1)  # (S, 1, H, W)

        ref_prototype = compute_ref_prototype(feat_refs_deb, ref_masks)

        # ha/wa are the ANCHOR (reference) feature-grid dims, read straight off the
        # encoder output: DINOv3 emits one patch token per patch_size² pixel block, so
        # this is always (anchor_image_height // patch_size, anchor_image_width //
        # patch_size) -- 1024/16 = 64 at the default image_size -- with no hardcoded
        # constant. "h"/"w" are kept as aliases for backward compat (external tooling
        # reads them), but they are the ANCHOR's, NOT the target's: consumers of the
        # TARGET grid must derive it from the target tensor via
        # utils.candidate_strategies.target_grid_hw. The two only coincide because
        # build_transform resizes both sides to the same square image_size.
        ctx = {"S": S, "C": C, "ha": ha, "wa": wa, "h": ha, "w": wa,
               "feat_refs_deb": feat_refs_deb, "ref_masks": ref_masks,
               "ref_prototype": ref_prototype}
        # Candidate-method-specific target-independent context (FAISS indices, or the
        # hybrid support/background banks + scorer). References are fixed across all
        # targets, so the strategy builds these once here and reuses them per tile —
        # passing the *same* tensor objects lets the hybrid scorer's id()-keyed caches hit.
        ctx.update(self._candidate_strategy.build_reference_context(feat_refs_deb, ref_masks))

        if self._needs_purification():
            # Phase 1: purify the raw reference mask and extract multi-modal anchors
            # (valid_centroids, global_mean) + the purified spatial union + ref_flat.
            # Target-independent, so it is computed once and reused across all tiles.
            # Shared with the star/multi_anchor seed methods (see _needs_purification).
            ctx.update(compute_purified_reference(
                feat_refs_deb, ref_masks, self.purify_min_population, self.purify_distance_threshold))
            # Plain background bank for the star/multi_anchor seed s^cross penalty.
            ctx["seed_bg_bank"] = build_bg_bank(feat_refs_deb.unsqueeze(0), ref_masks)

        return ctx

    def _needs_purification(self) -> bool:
        """Whether Phase-1 purification anchors are required by the active methods."""
        return (self.candidate_method == "spatial_trap"
                or self.seed_method in ("star", "multi_anchor"))

    def _candidate_mask(self, feat_tgt_deb: torch.Tensor, ctx: dict) -> torch.Tensor:
        """Locate candidate target patches given a precomputed reference context.

        Delegates to the active candidate strategy (utils.candidate_strategies),
        selected by candidate_method in __init__. Shared by the single-tile
        (predict_mask) and batched (segment_batch) paths.
        """
        return self._candidate_strategy.locate(feat_tgt_deb, ctx)

    def _aggregate_with_labels(self, feat_tgt: torch.Tensor, feat_tgt_deb: torch.Tensor,
                               tgt_image: torch.Tensor, ctx: dict,
                               candidate_mask: torch.Tensor,
                               cluster_labels: torch.Tensor) -> torch.Tensor:
        """Post-clustering target segmentation: prototypes + seed/aggregate + finalize.

        Shared by the single-tile (`_segment_with_context`) and batched (`segment_batch`)
        paths so both produce identical masks; only where ``cluster_labels`` is computed
        differs (inline vs. parallelized across the batch).
        """
        C = ctx["C"]
        # Target grid, derived from the target's own features -- not ctx["h"]/["w"]
        # (the ANCHOR's dims; see _build_reference_context / target_grid_hw).
        h, w = target_grid_hw(feat_tgt_deb)
        ref_prototype = ctx["ref_prototype"]
        K = int(cluster_labels.max().item()) + 1

        feat_tgt_deb_flat = feat_tgt_deb[0].reshape(C, -1).permute(1, 0)
        cluster_protos = compute_cluster_prototypes(feat_tgt_deb_flat, cluster_labels.view(-1), K)

        pred_mask = self._seed_and_aggregate(
            candidate_mask, cluster_labels, cluster_protos, K,
            ref_prototype, feat_tgt, feat_tgt_deb, h, w,
            valid_centroids=ctx.get("valid_centroids"),
            global_mean=ctx.get("global_mean"),
            seed_bg_bank=ctx.get("seed_bg_bank"),
        )
        return self._finalize_mask(pred_mask, tgt_image)

    def _segment_with_context(self, feat_tgt: torch.Tensor, feat_tgt_deb: torch.Tensor,
                              tgt_image: torch.Tensor, ctx: dict) -> torch.Tensor:
        """Per-target segmentation given a precomputed reference context.

        Identical to the target side of predict_mask; only the feature source differs
        (passed in, already encoded + debiased).
        """
        C = ctx["C"]
        # Target grid, derived from the target's own features (see target_grid_hw).
        h, w = target_grid_hw(feat_tgt_deb)
        with self._downstream_amp():
            candidate_mask = self._candidate_mask(feat_tgt_deb, ctx)
        if candidate_mask.sum() == 0:
            return self._finalize_mask(candidate_mask, tgt_image)

        # Clustering stays fp32 (no autocast) so the partition is bit-for-bit unchanged.
        # Debiased features -- see predict_mask / _encode_chunk for the other two sites.
        feat_tgt_deb_flat = feat_tgt_deb[0].reshape(C, -1).permute(1, 0)
        cluster_labels = agglomerative_clustering(feat_tgt_deb_flat, self.target_cluster_distance_threshold).reshape(h, w)
        with self._downstream_amp():
            return self._aggregate_with_labels(
                feat_tgt, feat_tgt_deb, tgt_image, ctx, candidate_mask, cluster_labels
            )

    # ──────── Positional debiasing ────────

    @torch.no_grad()
    def _build_positional_basis(self, device: str) -> torch.Tensor:
        """Estimate the positional subspace from a noise image via SVD.

        The probe forward MUST run in eval mode. This method is called from
        ``__init__``, where the encoder is still in TRAIN mode (callers only reach
        ``model.eval()`` after ``build_insid3`` returns), and DINOv3's RoPE applies
        random, train-ONLY coordinate augmentation -- see
        ``dinov3/layers/rope_position_encoding.py``'s
        ``if self.training and self.rescale_coords is not None:`` (likewise
        jitter_coords / shift_coords), an UNSEEDED ``uniform_()``. This repo's
        weights carry ``rescale_coords=2``, so in train mode the probe's coords were
        multiplied by a log-uniform factor in [1/2, 2] on every forward: the SVD
        basis -- and therefore the debiasing projection applied to EVERY reference
        and target feature in the pipeline -- came out different on every model
        build. That made candidate masks, seed selection and the output GeoJSON
        nondeterministic run-to-run (observed: the same tile's candidate count
        swinging ~290-540/4096 across identical invocations). eval() restores the
        deterministic probe this was always meant to be; the original mode is put
        back so this stays a local, side-effect-free measurement.
        """
        from torchvision.transforms.functional import normalize
        noise_img = normalize(
            torch.zeros(1, 3, self.image_size, self.image_size),
            mean=self._norm_stats["mean"], std=self._norm_stats["std"],
        ).to(device)
        encoder = self.encoder.to(device)
        was_training = encoder.training
        encoder.eval()
        try:
            with torch.no_grad():
                noise_fmaps = encoder.get_intermediate_layers(
                    noise_img, n=1, reshape=True
                )[0]
        finally:
            encoder.train(was_training)
        noise_fmaps = F.normalize(noise_fmaps, p=2, dim=1)

        E = einops.rearrange(noise_fmaps, 'b c h w -> c (b h w)')
        E = E - E.mean(dim=1, keepdim=True)
        U, _, _ = torch.linalg.svd(E, full_matrices=False)
        return U[:, :self.svd_components].contiguous()

    def _debias_features(self, fmaps_norm: torch.Tensor) -> torch.Tensor:
        """Project features onto the orthogonal complement of the positional subspace."""
        B, T, C, H, W = fmaps_norm.shape
        X = fmaps_norm.reshape(B * T, C, H * W)

        basis = self.positional_basis.to(X.device)
        P_perp = torch.eye(C, device=X.device, dtype=X.dtype) - basis @ basis.T
        X_deb = torch.matmul(P_perp.unsqueeze(0), X).reshape(B, T, C, H, W)
        return F.normalize(X_deb, p=2, dim=2)

    # ──────── Seed selection and cluster aggregation ────────

    def _seed_and_aggregate(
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
        valid_centroids: torch.Tensor | None = None,
        global_mean: torch.Tensor | None = None,
        seed_bg_bank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Delegate seed selection / cluster aggregation to the active seed strategy
        (utils.seed_strategies), selected by seed_method in __init__."""
        return self._seed_strategy.aggregate(
            candidate_mask, cluster_labels, cluster_protos, K,
            ref_prototype, feat_tgt, feat_tgt_deb, h, w,
            valid_centroids=valid_centroids, global_mean=global_mean,
            seed_bg_bank=seed_bg_bank)

    # ──────── Mask finalization ────────

    def _finalize_mask(self, mask: torch.Tensor, tgt_image: torch.Tensor) -> torch.Tensor:
        """Upsample feature-resolution mask, optionally with CRF refinement."""
        H, W = tgt_image.shape[-2:]
        up = upsample_mask(mask, H, W, mode=self.mask_upsample_mode)
        if self.mask_refiner == 'crf':
            up = crf_refine(self._crf, self._crf_band_px, self._crf_p_core, tgt_image, up,
                             norm_mean=self._norm_stats["mean"], norm_std=self._norm_stats["std"])
        # Resize to original target resolution
        if self.resize_to_orig_size:
            up = upsample_mask(up, self._orig_tgt_size[0], self._orig_tgt_size[1],
                               mode=self.mask_upsample_mode)
        return up
