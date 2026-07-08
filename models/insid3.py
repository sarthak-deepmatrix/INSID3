"""INSID3: In-context segmentation with a frozen DINOv3 encoder."""

from __future__ import annotations

import os
import contextlib
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
import math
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
)
from utils.data import build_transform, downsample_mask, load_image, load_mask
from utils.keypoints import kernel_softargmax_get_matches_logits, rescale_points
from utils.refinement import upsample_mask, init_crf, crf_refine
from utils import insid3_logging

logger = logging.getLogger(__name__)


class INSID3(nn.Module):
    """Training-free in-context segmentation using a frozen DINOv3 encoder."""

    def __init__(
        self,
        encoder: nn.Module,
        image_size: int = 1024,
        svd_components: int = 500,
        tau: float = 0.6,
        merge_threshold: float = 0.2,
        mask_refiner: str = "bilinear",
        resize_to_orig_size: bool = True,
        device: str = "cuda",
        candidate_method: str = "vote",
        bg_beta: float = 0.30,
        bg_gamma: float = 0.45,
        bg_top_k: int = 10,
        voting_method: str = "fixed",
        voting_bg_beta: float = 1.0,
        voting_gmm_offset: float | None = None,
        amp_dtype: str = "none",
        backward_matcher: str = "exact",
        cluster_workers: int = 0,
        amp_downstream: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.device = device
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
        self.tau = tau
        self.merge_threshold = merge_threshold
        self.mask_refiner = mask_refiner
        self.resize_to_orig_size = resize_to_orig_size
        if candidate_method not in ("vote", "contrastive"):
            raise ValueError(f"candidate_method must be 'vote' or 'contrastive', got {candidate_method!r}")
        self.candidate_method = candidate_method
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

        self._transform = build_transform(image_size)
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
                feat_flat = feats[i].reshape(C, -1).permute(1, 0)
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
            return submit_linkage(sub, self.tau, workers)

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

        # Candidate localization (forward + backward matching)
        if self.candidate_method == "contrastive":
            candidate_mask = self._locate_candidates_contrastive(
                feat_refs_deb, ref_masks, feat_tgt_deb, ref_prototype, h, w
            )
        else:
            candidate_mask = self._locate_candidates_vote(
                feat_refs_deb, ref_masks, feat_tgt_deb, ref_prototype, h, w
            )
        if candidate_mask.sum() == 0:
            return self._finalize_mask(candidate_mask, tgt_image)

        # Fine-grained clustering
        feat_tgt_flat = feat_tgt[0].reshape(C, -1).permute(1, 0)
        cluster_labels = agglomerative_clustering(feat_tgt_flat, self.tau).reshape(h, w)
        K = int(cluster_labels.max().item()) + 1

        feat_tgt_deb_flat = feat_tgt_deb[0].reshape(C, -1).permute(1, 0)
        cluster_protos = compute_cluster_prototypes(
            feat_tgt_deb_flat, cluster_labels.view(-1), K
        )

        # Seed selection and cluster aggregation
        pred_mask = self._seed_and_aggregate(
            candidate_mask, cluster_labels, cluster_protos, K,
            ref_prototype, feat_tgt, feat_tgt_deb, h, w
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
        feat_refs = F.normalize(self._extract_features_2d(ref_images), p=2, dim=1)  # (S, C, h, w)
        feat_refs_deb = self._debias_2d(feat_refs)
        S, C, h, w = feat_refs_deb.shape
        ref_masks = ref_masks.unsqueeze(1)  # (S, 1, H, W)

        ref_prototype = compute_ref_prototype(feat_refs_deb, ref_masks)

        # FAISS: references are fixed across all targets, so build the IVF index
        # once and reuse it for every tile. Vote needs a per-reference index; the
        # contrastive path needs a single index over the background bank.
        ref_indices = None
        bg_index = None
        if self.backward_matcher == "faiss":
            if self.candidate_method == "contrastive":
                bg_index = self._build_bg_ivf_index(feat_refs_deb.unsqueeze(0), ref_masks)
            else:
                ref_indices = self._build_ref_ivf_indices(feat_refs_deb.unsqueeze(0), ref_masks)

        return {"S": S, "C": C, "h": h, "w": w,
                "feat_refs_deb": feat_refs_deb, "ref_masks": ref_masks,
                "ref_prototype": ref_prototype,
                "ref_indices": ref_indices, "bg_index": bg_index}

    def _candidate_mask(self, feat_tgt_deb: torch.Tensor, ctx: dict) -> torch.Tensor:
        """Locate candidate target patches given a precomputed reference context."""
        h, w = ctx["h"], ctx["w"]
        ref_masks = ctx["ref_masks"]
        ref_prototype = ctx["ref_prototype"]
        feat_refs_deb = ctx["feat_refs_deb"].unsqueeze(0)  # (1, S, C, h, w)
        if self.candidate_method == "contrastive":
            return self._locate_candidates_contrastive(
                feat_refs_deb, ref_masks, feat_tgt_deb, ref_prototype, h, w,
                bg_index=ctx.get("bg_index"),
            )
        return self._locate_candidates_vote(
            feat_refs_deb, ref_masks, feat_tgt_deb, ref_prototype, h, w,
            ref_indices=ctx.get("ref_indices"),
        )

    def _aggregate_with_labels(self, feat_tgt: torch.Tensor, feat_tgt_deb: torch.Tensor,
                               tgt_image: torch.Tensor, ctx: dict,
                               candidate_mask: torch.Tensor,
                               cluster_labels: torch.Tensor) -> torch.Tensor:
        """Post-clustering target segmentation: prototypes + seed/aggregate + finalize.

        Shared by the single-tile (`_segment_with_context`) and batched (`segment_batch`)
        paths so both produce identical masks; only where ``cluster_labels`` is computed
        differs (inline vs. parallelized across the batch).
        """
        C, h, w = ctx["C"], ctx["h"], ctx["w"]
        ref_prototype = ctx["ref_prototype"]
        K = int(cluster_labels.max().item()) + 1

        feat_tgt_deb_flat = feat_tgt_deb[0].reshape(C, -1).permute(1, 0)
        cluster_protos = compute_cluster_prototypes(feat_tgt_deb_flat, cluster_labels.view(-1), K)

        pred_mask = self._seed_and_aggregate(
            candidate_mask, cluster_labels, cluster_protos, K,
            ref_prototype, feat_tgt, feat_tgt_deb, h, w
        )
        return self._finalize_mask(pred_mask, tgt_image)

    def _segment_with_context(self, feat_tgt: torch.Tensor, feat_tgt_deb: torch.Tensor,
                              tgt_image: torch.Tensor, ctx: dict) -> torch.Tensor:
        """Per-target segmentation given a precomputed reference context.

        Identical to the target side of predict_mask; only the feature source differs
        (passed in, already encoded + debiased).
        """
        C, h, w = ctx["C"], ctx["h"], ctx["w"]
        with self._downstream_amp():
            candidate_mask = self._candidate_mask(feat_tgt_deb, ctx)
        if candidate_mask.sum() == 0:
            return self._finalize_mask(candidate_mask, tgt_image)

        # Clustering stays fp32 (no autocast) so the partition is bit-for-bit unchanged.
        feat_tgt_flat = feat_tgt[0].reshape(C, -1).permute(1, 0)
        cluster_labels = agglomerative_clustering(feat_tgt_flat, self.tau).reshape(h, w)
        with self._downstream_amp():
            return self._aggregate_with_labels(
                feat_tgt, feat_tgt_deb, tgt_image, ctx, candidate_mask, cluster_labels
            )

    # ──────── Positional debiasing ────────

    @torch.no_grad()
    def _build_positional_basis(self, device: str) -> torch.Tensor:
        """Estimate the positional subspace from a noise image via SVD."""
        from torchvision.transforms.functional import normalize
        noise_img = normalize(
            torch.zeros(1, 3, self.image_size, self.image_size),
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
        ).to(device)
        noise_fmaps = self.encoder.to(device).get_intermediate_layers(
            noise_img, n=1, reshape=True
        )[0]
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

    # ──────── Candidate localization ────────

    def _build_ref_ivf_indices(self, feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor) -> list:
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

    def _locate_candidates_vote(
        self,
        feat_refs_deb: torch.Tensor,
        ref_masks: torch.Tensor,
        feat_tgt_deb: torch.Tensor,
        ref_prototype: torch.Tensor,
        h: int,
        w: int,
        ref_indices: list | None = None,
    ) -> torch.Tensor:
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

        use_faiss = self.backward_matcher == "faiss"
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

    def _build_bg_bank(self, feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor) -> torch.Tensor | None:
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

    def _build_fg_bank(self, feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor) -> torch.Tensor | None:
        """Concatenate FOREGROUND patches across references → (N_fg, C), or None.

        Mirror of _build_bg_bank on the mask==1 side. Not used by the scoring
        rule itself — only by the INSID3_LOG diagnostic logger, which records
        each target's top-K similarities to both banks.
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

    def _build_bg_ivf_index(self, feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor):
        """Build a GPU IVF-Flat index over the background bank (faiss contrastive)."""
        from utils.ann import build_ivf_index
        bg_bank = self._build_bg_bank(feat_refs_deb, ref_masks)
        return build_ivf_index(bg_bank) if bg_bank is not None else None

    def _locate_candidates_contrastive(
        self,
        feat_refs_deb: torch.Tensor,
        ref_masks: torch.Tensor,
        feat_tgt_deb: torch.Tensor,
        ref_prototype: torch.Tensor,
        h: int,
        w: int,
        bg_index=None,
    ) -> torch.Tensor:
        """Find candidate target patches via soft contrastive thresholding.

        sim_final = sim_pos - bg_beta * sim_bg, thresholded at bg_gamma, where
        sim_bg is the mean similarity to the top-K nearest background patches.
        With backward_matcher == "faiss" the top-K search uses GPU IVF-Flat ANN
        instead of the brute-force matmul; bg_index, when supplied, is a prebuilt
        index over the (target-independent) background bank.
        """
        sim_pos = torch.einsum('bchw,cd->bhw', feat_tgt_deb, ref_prototype).squeeze(0)  # (h, w)
        tgt_flat = feat_tgt_deb[0].reshape(feat_tgt_deb.shape[1], -1).T  # (h*w, C)

        log_on = insid3_logging.enabled()  # INSID3_LOG=1; default off → this if is the only cost
        topk_bg_log = None  # (T, ≥Kb) on-device, exact path only; faiss logs recompute exactly
        bg_bank = None

        if self.backward_matcher == "faiss":
            from utils.ann import ivf_topk_mean
            if bg_index is None:
                bg_index = self._build_bg_ivf_index(feat_refs_deb, ref_masks)
            if bg_index is not None:
                k = min(self.bg_top_k, bg_index.ntotal)
                sim_bg = ivf_topk_mean(bg_index, tgt_flat, k).reshape(h, w)
            else:
                sim_bg = torch.zeros_like(sim_pos)
        else:
            bg_bank = self._build_bg_bank(feat_refs_deb, ref_masks)  # (N_bg, C) or None
            if bg_bank is not None:
                k = min(self.bg_top_k, bg_bank.shape[0])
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

        if self.voting_method == "fixed":
            # Legacy HITL-tuned cutoff — byte-identical to the production path.
            sim_final = sim_pos - self.bg_beta * sim_bg
            candidate_mask = sim_final > self.bg_gamma
            if candidate_mask.sum() == 0:
                # quantile() rejects bf16 (autocast/amp_downstream), so compute it in fp32.
                candidate_mask = sim_final > float(torch.quantile(sim_final.float(), 0.9))
        else:
            # Unsupervised per-interaction threshold on S = sim_pos - sim_bg (no
            # bg_beta/bg_gamma). An empty mask is the CORRECT output for an absent
            # target, so we deliberately do NOT apply the 0.9-quantile fallback:
            # predict_mask already short-circuits on candidate_mask.sum()==0.
            from models.adaptive_threshold import segment_scores
            s = (sim_pos - self.voting_bg_beta * sim_bg)
            mask_np, _thr, _info = segment_scores(
                s.detach().float().cpu().numpy().reshape(-1), method=self.voting_method,
                gmm_offset=self.voting_gmm_offset)
            candidate_mask = torch.as_tensor(
                mask_np.reshape(sim_pos.shape), device=sim_pos.device)
            # One-time proof the adaptive path is actually driving the mask (not a
            # silent fall-through to 'fixed'). Logged once per model instance.
            if not getattr(self, "_voting_method_logged", False):
                self._voting_method_logged = True
                logger.info(
                    "INSID3 voting_method=%r active: adaptive threshold on "
                    "S=sim_pos-%.4f*sim_bg (thr=%.4f, %d/%d patches FG on first tile)",
                    self.voting_method, self.voting_bg_beta,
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

    def _log_voting_diagnostics(
        self,
        feat_refs_deb: torch.Tensor,
        ref_masks: torch.Tensor,
        tgt_flat: torch.Tensor,
        sim_pos: torch.Tensor,
        sim_bg: torch.Tensor,
        topk_bg_log: torch.Tensor | None,
        bg_bank: torch.Tensor | None,
        bg_index,
    ) -> None:
        """INSID3_LOG capture for _locate_candidates_contrastive (see insid3_logging).

        Per target patch (T = h*w): pos_sim as used for the decision, top-32
        similarities to the foreground and background banks (NaN-padded when a
        bank has fewer entries), the decision's avg-topK bg term (bg_sim_used,
        exact even under the faiss matcher where topk_bg_sims is recomputed
        brute-force), and label = -1 (no accepted mask exists at scoring time;
        attach later via insid3_logging.attach_label). Top-K selection stays
        on-device; only (T, 32) slices move to host.
        """
        import hashlib

        K = insid3_logging.TOP_K_LOG
        T = tgt_flat.shape[0]

        if topk_bg_log is None:  # faiss decision path: log exact top-K brute-force
            if bg_bank is None:
                bg_bank = self._build_bg_bank(feat_refs_deb, ref_masks)
            if bg_bank is not None:
                topk_bg_log = (tgt_flat @ bg_bank.T).topk(min(K, bg_bank.shape[0]), dim=1).values

        fg_bank = self._build_fg_bank(feat_refs_deb, ref_masks)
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
            "gamma_used": float(self.bg_gamma),
            "beta_used": float(self.bg_beta),
            "gamma_bo": None if self.bg_gamma_bo is None else float(self.bg_gamma_bo),
            "beta_bo": None if self.bg_beta_bo is None else float(self.bg_beta_bo),
            # Extras for offline bookkeeping (supersets of the required schema).
            "n_targets": int(T),
            "feat_h": int(h),
            "feat_w": int(w),
            "kf_valid": 0 if fg_bank is None else min(K, int(fg_bank.shape[0])),
            "kb_valid": 0 if topk_bg_log is None else min(K, int(topk_bg_log.shape[1])),
            "bg_top_k_used": int(self.bg_top_k),
            "backward_matcher": self.backward_matcher,
        }
        insid3_logging.log_interaction(arrays, meta)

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
    ) -> torch.Tensor:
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
        final_mask[valid] = combined[cluster_labels[valid]] > self.merge_threshold
        return final_mask

    # ──────── Mask finalization ────────

    def _finalize_mask(self, mask: torch.Tensor, tgt_image: torch.Tensor) -> torch.Tensor:
        """Upsample feature-resolution mask, optionally with CRF refinement."""
        H, W = tgt_image.shape[-2:]
        up = upsample_mask(mask, H, W)
        if self.mask_refiner == 'crf':
            up = crf_refine(self._crf, self._crf_band_px, self._crf_p_core, tgt_image, up)
        # Resize to original target resolution
        if self.resize_to_orig_size:
            up = upsample_mask(up, self._orig_tgt_size[0], self._orig_tgt_size[1])
        return up
