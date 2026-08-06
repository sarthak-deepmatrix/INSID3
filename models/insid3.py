"""INSID3: In-context segmentation with a frozen DINOv3 encoder."""

from __future__ import annotations

import contextlib
import logging
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from PIL import Image

from ..utils.clustering import (
    agglomerative_clustering,
    cosine_distance_cpu,
    submit_linkage,
    compute_cluster_prototypes,
    compute_ref_prototype,
    compute_purified_reference,
    set_cluster_matmul_dtype,
)
from ..utils.data import build_transform, load_image, load_mask
from ..utils.refinement import upsample_mask
from ..utils.candidate import (build_candidate_context, locate_candidates,
                               locate_candidates_batch, target_grid_hw)
from ..utils.scoring import DEFAULT_CHUNK_SIZE, compute_global_bg
from ..utils.seeds import aggregate as aggregate_clusters

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SeedParams:
    """Tunables for the seed/aggregation stage (docs/APPROACH.md §6, §8).

    Grouped into one object because they travel together into
    :func:`INSID3.utils.seeds.aggregate` and were previously read off the model
    via a back-reference. Defaults are the documented production values.
    """

    bg_beta: float = 3.0
    bg_top_k: int = 4
    shield_lambda: float = 0.85
    penalty_power: float = 2.0
    hybrid_alpha: float = 0.5
    # Purity margin above the seed GMM's Bayes crossing. Positive is stricter
    # than the natural valley, on purpose.
    seed_gmm_offset: float = 0.15
    # Hard floor on a seed's raw semantic_score. THE most consequential veto in the
    # pipeline: no fallback past it, so a tile with no cluster this confident
    # returns empty. Check this first when a tile is unexpectedly blank.
    seed_confidence_floor: float = 0.43
    # Exponent softening the candidate-coverage area weight. 1.0 = raw fraction
    # (aggressive bleed veto); lower pulls it toward 1.0 so small, sparsely
    # covered targets aren't crushed alongside genuine cluster bleed.
    area_weight_delta: float = 0.5
    kmeans_absolute_bg_veto: float = 0.30
    kmeans_absolute_fg_pass: float = 0.50
    kmeans_min_r2: float = 0.60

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
        resize_to_orig_size: bool = True,
        nearest_mask_upsample: bool = True,
        device: str = "cuda",
        cluster_distance_threshold: float = 0.35,
        purify_min_population: float = 0.05,
        purify_distance_threshold: float = 0.35,
        amp_candidate: bool = False,
        gmm_backend: str = "torch",
        hybrid_cluster_tbs_smooth: bool = True,
        analyze_scores_min_score: float = 0.25,
        seed_params: SeedParams | None = None,
        amp_encoder: bool = False,
        cluster_workers: int = 0,
        amp_downstream: bool = False,
        amp_clustering: bool = True,
        normalization: str = "sat",
        scoring_chunk_size: int = DEFAULT_CHUNK_SIZE,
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
        # Rows of the target scored against the background bank at a time. Pure
        # peak-memory / throughput dial: chunking is over query rows only and every chunk
        # scores the whole bank, so the scores are unchanged. The transient it bounds is
        # chunk x N_bg fp32 — 716 MiB at 512 rows against a 350k-row bank, which is where
        # a large reference set actually spends its VRAM on the target path.
        self.scoring_chunk_size = scoring_chunk_size
        # bf16 autocast for the encoder forward only; features are recast to fp32 so
        # all downstream matching/clustering/SVD math is numerically unchanged.
        # Every amp_* knob in this package is a plain bool: bf16 is the only reduced
        # precision any of them selects, so there is one precision story rather than a
        # per-stage dtype matrix.
        self._amp_encoder = bool(amp_encoder)
        # Optional bf16 autocast for the POST-encode matmuls (candidate + finalize), the
        # two remaining GPU poles. A speed/accuracy trade-off: it perturbs the candidate
        # score slightly. It does NOT govern clustering, which carries its own explicit
        # bf16 policy (see amp_clustering below).
        # Mutable so the preview app can toggle it live (like bg_beta) without a rebuild.
        self._amp_downstream = bool(amp_downstream)
        # bf16 for the clustering matmuls (utils/clustering.py). On by default. Unlike
        # amp_downstream this shifts cluster labels *discretely* — near-tied pairs can
        # merge in a different order — so partitions are not reproducible against fp32.
        # Set False when comparing against an fp32 baseline or chasing a label change.
        # Process-wide, not per-instance: see set_cluster_matmul_dtype's docstring.
        self.amp_clustering = bool(amp_clustering)
        set_cluster_matmul_dtype(self.amp_clustering)
        self.image_size = image_size
        self.svd_components = svd_components
        self.target_cluster_distance_threshold = target_cluster_distance_threshold
        self.merge_threshold = merge_threshold
        self.resize_to_orig_size = resize_to_orig_size
        # Mask upsampling interpolation for _finalize_mask. "nearest" (default) keeps
        # the hard patch-block boundaries, avoiding the interpolation blur / fine-detail
        # loss; "bilinear" (legacy) smooths then re-binarizes at 0.5.
        self.mask_upsample_mode = "nearest" if nearest_mask_upsample else "bilinear"
        # Seed/aggregation tunables (docs/APPROACH.md §6, §8). One object rather
        # than a dozen attributes read back off self by a strategy back-reference.
        self.seed_params = seed_params or SeedParams()
        # Cosine-distance cutoff for agglomerating the reference support patches
        # into the positive-anchor centroids the candidate score matches against.
        self.cluster_distance_threshold = cluster_distance_threshold
        # Pre-GMM 3x3 median smoothing of the per-patch score grid, and the hard
        # floor on the raw candidate score (§4).
        self.hybrid_cluster_tbs_smooth = hybrid_cluster_tbs_smooth
        self.analyze_scores_min_score = analyze_scores_min_score
        # [purification] min in-mask cluster population weight to survive, and the
        # cosine-distance cutoff for that clustering (Phase 1, §3).
        #
        # Every *_distance_threshold in this codebase is a cosine distance in [0, 2]
        # and reaches scipy's fcluster uninverted. That was not always true: the
        # clustering helpers used to take a *similarity* `tau` and invert it
        # internally, so purification pre-inverted its value to compensate while the
        # target threshold did not -- two similarly-named knobs, two conventions,
        # indistinguishable at the default 0.5 because it is the fixed point of
        # x -> 1-x. The inversion is gone; do not reintroduce it.
        self.purify_min_population = purify_min_population
        self.purify_distance_threshold = purify_distance_threshold
        # bf16 autocast for the candidate scorer only. Deliberately NOT governed by
        # amp_downstream: the candidate selection is a hard argmax, so this flips
        # discrete decisions rather than just rounding them.
        self.amp_candidate = bool(amp_candidate)
        # Where the candidate GMM runs. "torch" fits the whole chunk on-device;
        # "numpy" is the per-tile host path, which is the reference behaviour. NOT
        # bit-equivalent -- see the backend note at the head of utils/gmm.py.
        if gmm_backend not in ("torch", "numpy"):
            raise ValueError(
                f"gmm_backend must be 'torch' or 'numpy', got {gmm_backend!r}")
        self.gmm_backend = gmm_backend

        self.positional_basis = self._build_positional_basis(self.device)

        self._transform = build_transform(image_size, self._norm_stats["mean"], self._norm_stats["std"])
        self.reset_state()

    def reset_state(self) -> None:
        """Clear cached reference/target inputs and their original sizes."""
        # Per-tile seed-stage scores and the branch the final threshold took.
        # The only introspection hook into why a tile came out the way it did --
        # kmeans_info["reason"] names the §6.6 branch directly. None until a tile
        # reaches the aggregation stage, and reset here so a later read can never
        # pick up a previous tile's values.
        self.last_diagnostics = None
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
        tens, sizes = [], []
        for t in targets:
            img_t, size = load_image(t, self._transform, self.device)  # (1, C, H, W)
            tens.append(img_t)
            sizes.append(size)
        # Only the SHAPE of each target tensor survives into the state dict: _finalize_mask
        # reads nothing else off it. Keeping the tensors themselves pinned a full
        # (1, C, image_size, image_size) fp32 image per tile for every chunk in flight
        # (~12 MiB x batch x depth+1) purely to read two integers.
        tgt_hw = [tuple(t.shape[-2:]) for t in tens]
        x = torch.cat(tens, dim=0)                                         # (n, C, H, W)
        feats = F.normalize(self._extract_features_2d(x), p=2, dim=1)      # (n, C, h, w)
        feats_deb = self._debias_2d(feats)

        n_chunk = len(tens)
        del tens, x  # the encoder has consumed them; nothing downstream needs the pixels
        # One scoring pass + one GMM for the whole chunk, and one host round-trip for
        # the candidate counts — instead of a score/sync/CPU-GMM/upload cycle per tile.
        p = self.seed_params
        with self._downstream_amp():
            cand_masks, cand_counts = locate_candidates_batch(
                feats_deb, ctx["scoring_ctx"], beta=p.bg_beta, top_k=p.bg_top_k,
                shield_lambda=p.shield_lambda, penalty_power=p.penalty_power,
                hybrid_alpha=p.hybrid_alpha, smooth=self.hybrid_cluster_tbs_smooth,
                min_score=self.analyze_scores_min_score, C=C,
                amp_bf16=self.amp_candidate, gmm_backend=self.gmm_backend,
                chunk_size=self.scoring_chunk_size)
        dists, ns, to_cluster = [None] * n_chunk, [0] * n_chunk, []
        for i in range(n_chunk):
            if cand_counts[i] == 0:
                continue  # no candidates → no clustering needed (finalized empty below)
            # Debiased features: partition target clusters on the positionally-debiased
            # space (matches predict_mask / _segment_with_context), not the raw space.
            feat_flat = feats_deb[i].reshape(C, -1).permute(1, 0)
            dists[i], ns[i] = cosine_distance_cpu(feat_flat)
            to_cluster.append(i)
        return {"targets": targets, "tgt_hw": tgt_hw, "sizes": sizes,
                "feats": feats, "feats_deb": feats_deb, "cand_masks": cand_masks,
                "cand_counts": cand_counts,
                "dists": dists, "ns": ns, "to_cluster": to_cluster}

    def _submit_chunk_clustering(self, state: dict, batch_size: int):
        """Phase 2: dispatch the chunk's linkages to the pool; returns a LinkageHandle.

        scipy linkage holds the GIL, so the tiles cluster in separate processes — the step
        that stalled the GPU once per tile is spread across cores. The handle defers the
        blocking ``.result()`` to finalize time so the caller can encode ahead meanwhile.
        """
        workers = self._cluster_workers or min(max(1, batch_size), os.cpu_count() or 1)
        sub = [(state["dists"][i], state["ns"][i]) for i in state["to_cluster"]]
        return submit_linkage(sub, self.target_cluster_distance_threshold, workers)

    def _finalize_chunk(self, state: dict, handle, ctx: dict) -> list:
        """Phase 3 (GPU): resolve labels, then prototypes + aggregation + finalize per tile."""
        labels_np = dict(zip(state["to_cluster"], handle.result()))  # block on the pool (CPU long pole)
        feats, feats_deb = state["feats"], state["feats_deb"]
        cand_masks, tgt_hw, sizes = state["cand_masks"], state["tgt_hw"], state["sizes"]
        cand_counts = state["cand_counts"]
        _, _, h, w = feats_deb.shape
        masks = []
        with self._downstream_amp():  # prototypes + aggregation + upsample (GPU)
            for i in range(len(tgt_hw)):
                self._orig_tgt_size = sizes[i]  # _finalize_mask resizes to the per-target size
                if cand_counts[i] == 0:
                    masks.append(self._finalize_mask(cand_masks[i], tgt_hw[i]))
                    continue
                cluster_labels = torch.from_numpy(labels_np[i]).long().to(self.device).reshape(h, w)
                # K straight off the host array: labels_np[i] is right here, so
                # cluster_labels.max().item() would sync to re-read a known value.
                masks.append(self._aggregate_with_labels(
                    feats[i:i + 1], feats_deb[i:i + 1], tgt_hw[i], ctx, cand_masks[i],
                    cluster_labels, K=int(labels_np[i].max()) + 1
                ))
        return masks

    def encode_reference_core(self) -> dict:
        """Encode the already-set references into the portable core context.

        The encoder half of the reference side. Call
        :meth:`derive_reference_context` on the result (or use
        :meth:`build_reference_context`, which does both) before segmenting —
        segmentation reads keys only the derive step adds.
        """
        if self._ref_images is None or self._ref_masks is None:
            raise RuntimeError('encode_reference_core() requires reference image(s) and mask(s).')
        return self._build_reference_context(self._ref_images, self._ref_masks)

    def build_reference_context(self) -> dict:
        """Encode the already-set references into a ready-to-use context for segment_stream."""
        return self.derive_reference_context(self.encode_reference_core())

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

        # Phase 1: purify the raw reference mask into multi-modal positive anchors.
        purif = compute_purified_reference(
            feat_refs_deb[0], ref_masks, self.purify_min_population, self.purify_distance_threshold,
            workers=self._cluster_workers or (os.cpu_count() or 1))

        # Candidate localization — same code as the batched path, so the
        # single-tile and batched paths agree.
        scoring_ctx = build_candidate_context(
            feat_refs_deb[0], ref_masks, self.cluster_distance_threshold)
        # The seed stage's background bank IS the scorer's: build_candidate_context
        # already called build_bg_bank on these exact inputs. Aliasing rather than
        # rebuilding saves a full (N_bg, C) copy — near a whole extra copy of the
        # reference features, since background rects contribute every patch. Safe
        # because every consumer is read-only (scoring.topk_similarities, and
        # seeds.py's out-of-place F.normalize).
        seed_bg_bank = scoring_ctx.bg_bank

        candidate_mask = self._candidate_mask(feat_tgt_deb, {"C": C, "scoring_ctx": scoring_ctx})
        if candidate_mask.sum() == 0:
            return self._finalize_mask(candidate_mask, tgt_image.shape[-2:])

        # Fine-grained clustering (debiased features -- see _segment_with_context)
        feat_tgt_deb_flat = feat_tgt_deb[0].reshape(C, -1).permute(1, 0)
        cluster_labels = agglomerative_clustering(feat_tgt_deb_flat, self.target_cluster_distance_threshold).reshape(h, w)
        K = int(cluster_labels.max().item()) + 1

        cluster_protos = compute_cluster_prototypes(
            feat_tgt_deb_flat, cluster_labels.view(-1), K
        )

        # Seed selection and cluster aggregation
        pred_mask, self.last_diagnostics = aggregate_clusters(
            candidate_mask, cluster_labels, cluster_protos, K, feat_tgt, h, w,
            valid_centroids=purif.get("valid_centroids"),
            global_mean=purif.get("global_mean"),
            seed_bg_bank=seed_bg_bank,
            params=self.seed_params,
            seed_global_bg=compute_global_bg(purif["global_mean"], seed_bg_bank),
        )

        return self._finalize_mask(pred_mask, tgt_image.shape[-2:])

    # ──────── Inference: semantic correspondence ────────

    # ──────── Feature extraction ────────

    def _downstream_amp(self):
        """Optional bf16 autocast for the post-encode candidate + finalize matmuls.

        A speed/accuracy trade-off toggled via ``self._amp_downstream`` (no-op on CPU).
        This context covers the matching/aggregation matmuls only. The clustering
        distance is not governed by it either way: ``utils/clustering.py`` casts to bf16
        explicitly, so it is bf16 on CUDA even with ``amp_downstream`` off.
        Returns a nullcontext when disabled.
        """
        if self._amp_downstream and str(self.device).startswith("cuda"):
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Single encoder entry point. Runs get_intermediate_layers under optional
        bf16 autocast and returns fp32 features so downstream math stays fp32."""
        if self._amp_encoder and x.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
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
        """Encode references once into the portable core context.

        Holds the encoder's output alone: the debiased reference features, the
        masks, and the averaged foreground prototype. Everything *derived* from
        those is added by :meth:`derive_reference_context`, which must be called
        before segmenting — see its docstring for why the split exists.
        """
        feat_refs = F.normalize(self._extract_features_2d(ref_images), p=2, dim=1)  # (S, C, ha, wa)
        feat_refs_deb = self._debias_2d(feat_refs)
        S, C, ha, wa = feat_refs_deb.shape
        ref_masks = ref_masks.unsqueeze(1)  # (S, 1, H, W)

        # ha/wa are the ANCHOR (reference) feature-grid dims, read straight off the
        # encoder output: DINOv3 emits one patch token per patch_size**2 pixel block,
        # so this is always (anchor_height // patch_size, anchor_width // patch_size)
        # -- 1024/16 = 64 at the default image_size -- with no hardcoded constant.
        # "h"/"w" are kept as aliases because external tooling reads them, but they
        # are the ANCHOR's, NOT the target's: consumers of the TARGET grid must
        # derive it from the target tensor via target_grid_hw. The two coincide only
        # because build_transform resizes both sides to the same square image_size.
        return {"S": S, "C": C, "ha": ha, "wa": wa, "h": ha, "w": wa,
                "feat_refs_deb": feat_refs_deb, "ref_masks": ref_masks,
                "ref_prototype": compute_ref_prototype(feat_refs_deb, ref_masks)}

    def derive_reference_context(self, ctx: dict) -> dict:
        """Add the target-independent derived quantities to a core context, in place.

        Split out from :meth:`_build_reference_context` because the two halves have
        different dependencies: that one needs the encoder, this one needs
        ``cluster_distance_threshold`` / ``purify_*`` / ``amp_clustering``. Nothing
        here looks at a target, so it is computed once per reference set however many
        targets follow — and it is expensive, being two agglomerative clusterings on
        the CPU. Neither scales with the reference count any more:
        ``build_candidate_context``'s subsamples to ``CLUSTER_MAX_POINTS``, and
        ``compute_purified_reference``'s is per-reference (bounded by ``h*w``) with a
        cheap cross-reference merge on top.

        Which is why ``INSID3.reference_bundle`` now *serializes* the result, keyed by
        those four knobs, so the encode run pays it instead of every consumer. This
        method remains the single source of truth: a bundle whose knobs match is
        reused verbatim, and any mismatch falls back to calling this. See
        ``reference_bundle.restore_derived``.

        Callers that load a bundle must call this before segmenting, unless
        ``restore_derived`` already populated the same keys.
        """
        feat_refs_deb, ref_masks = ctx["feat_refs_deb"], ctx["ref_masks"]
        # The reference side is fixed across every target, so the scoring context
        # (support centroids, global anchor, background shield) is built once.
        ctx["scoring_ctx"] = build_candidate_context(
            feat_refs_deb, ref_masks, self.cluster_distance_threshold)
        # Phase 1 (§3): purify the raw reference mask into multi-modal anchors
        # (valid_centroids, global_mean) plus the purified spatial union.
        # Only the anchors are kept. compute_purified_reference also returns ``ref_flat``
        # (every reference patch, i.e. a FULL extra copy of the reference features) and
        # ``purified_in_ref``; nothing in this package reads either, and ctx lives for the
        # whole target run, so retaining them cost S x 16 MiB for nothing. The function's
        # return contract is unchanged — an external caller still gets them.
        purif = compute_purified_reference(
            feat_refs_deb, ref_masks, self.purify_min_population, self.purify_distance_threshold,
            workers=self._cluster_workers or (os.cpu_count() or 1))
        ctx["valid_centroids"] = purif["valid_centroids"]
        ctx["global_mean"] = purif["global_mean"]
        # Background bank for the seed-stage penalty shield. This is the SAME bank
        # build_candidate_context just built from the same feat_refs_deb/ref_masks, so
        # it is aliased rather than rebuilt: the second build_bg_bank call was a full
        # duplicate (N_bg, C) tensor held for the whole run, and background rects
        # contribute every one of their patches. Every consumer reads it without
        # mutating (scoring.topk_similarities; seeds.py normalizes out-of-place), so
        # sharing one tensor is safe.
        ctx["seed_bg_bank"] = ctx["scoring_ctx"].bg_bank
        # cos(mu_global, m_i) over that bank: reference-side only, so it is computed here
        # rather than rebuilt per tile inside semantic_cluster_scores. Deliberately NOT
        # serialized into the bundle's derived block — reference_bundle.restore_derived
        # recomputes it from global_mean + bg_bank, which keeps every existing v2 bundle
        # valid (no version bump, no forced re-derive) for the cost of one matvec.
        ctx["seed_global_bg"] = compute_global_bg(ctx["global_mean"], ctx["seed_bg_bank"])
        return ctx

    def _candidate_mask(self, feat_tgt_deb: torch.Tensor, ctx: dict) -> torch.Tensor:
        """Locate candidate target patches given a precomputed reference context.

        Shared by the single-tile (predict_mask) and batched (segment_batch) paths.
        """
        p = self.seed_params
        return locate_candidates(
            feat_tgt_deb, ctx["scoring_ctx"], beta=p.bg_beta, top_k=p.bg_top_k,
            shield_lambda=p.shield_lambda, penalty_power=p.penalty_power,
            hybrid_alpha=p.hybrid_alpha, smooth=self.hybrid_cluster_tbs_smooth,
            min_score=self.analyze_scores_min_score, C=ctx["C"],
            amp_bf16=self.amp_candidate, chunk_size=self.scoring_chunk_size)

    def _aggregate_with_labels(self, feat_tgt: torch.Tensor, feat_tgt_deb: torch.Tensor,
                               tgt_hw: tuple[int, int], ctx: dict,
                               candidate_mask: torch.Tensor,
                               cluster_labels: torch.Tensor,
                               K: int | None = None) -> torch.Tensor:
        """Post-clustering target segmentation: prototypes + seed/aggregate + finalize.

        Shared by the single-tile (`_segment_with_context`) and batched (`segment_batch`)
        paths so both produce identical masks; only where ``cluster_labels`` is computed
        differs (inline vs. parallelized across the batch).
        """
        C = ctx["C"]
        # Target grid, derived from the target's own features -- not ctx["h"]/["w"]
        # (the ANCHOR's dims; see _build_reference_context / target_grid_hw).
        h, w = target_grid_hw(feat_tgt_deb)
        # Callers that built cluster_labels from a host array pass K in; deriving it
        # here costs a GPU sync for a value they already had.
        if K is None:
            K = int(cluster_labels.max().item()) + 1

        feat_tgt_deb_flat = feat_tgt_deb[0].reshape(C, -1).permute(1, 0)
        cluster_protos = compute_cluster_prototypes(feat_tgt_deb_flat, cluster_labels.view(-1), K)

        pred_mask, self.last_diagnostics = aggregate_clusters(
            candidate_mask, cluster_labels, cluster_protos, K, feat_tgt, h, w,
            valid_centroids=ctx.get("valid_centroids"),
            global_mean=ctx.get("global_mean"),
            seed_bg_bank=ctx.get("seed_bg_bank"),
            params=self.seed_params,
            seed_global_bg=ctx.get("seed_global_bg"),
        )
        return self._finalize_mask(pred_mask, tgt_hw)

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
            return self._finalize_mask(candidate_mask, tgt_image.shape[-2:])

        # Clustering carries its own bf16 policy inside utils/clustering.py (explicit
        # casts, not autocast, so it applies on every path regardless of amp_downstream).
        # Debiased features -- see predict_mask / _encode_chunk for the other two sites.
        feat_tgt_deb_flat = feat_tgt_deb[0].reshape(C, -1).permute(1, 0)
        cluster_labels = agglomerative_clustering(feat_tgt_deb_flat, self.target_cluster_distance_threshold).reshape(h, w)
        with self._downstream_amp():
            return self._aggregate_with_labels(
                feat_tgt, feat_tgt_deb, tgt_image.shape[-2:], ctx, candidate_mask, cluster_labels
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

    # ──────── Mask finalization ────────

    def _finalize_mask(self, mask: torch.Tensor, tgt_hw: tuple[int, int]) -> torch.Tensor:
        """Upsample the feature-resolution mask to image resolution.

        Nearest-neighbour by default, preserving the hard patch edges for the
        caller's CRF post-processing to resolve. There is deliberately no
        in-model CRF: the pipeline's MaskFilterPipeline does that downstream.

        Takes the target's (H, W) rather than the target tensor: the pixels were never
        needed here, and holding them so this could read ``.shape`` kept a full image
        per in-flight tile alive in ``_encode_chunk``'s state dict.
        """
        H, W = tgt_hw
        up = upsample_mask(mask, H, W, mode=self.mask_upsample_mode)
        # Resize to original target resolution
        if self.resize_to_orig_size:
            up = upsample_mask(up, self._orig_tgt_size[0], self._orig_tgt_size[1],
                               mode=self.mask_upsample_mode)
        return up
