"""Candidate-patch localization (docs/APPROACH.md §4).

Two steps, split by what they depend on:

``build_candidate_context`` marshals the debiased reference features into the
support/background banks the scorer needs and precomputes everything that does
not depend on the target. Runs once per reference set.

``locate_candidates`` scores one target tile's patches and selects the
foreground set via GMM component assignment (:func:`INSID3.utils.gmm.analyze_scores`:
BIC-select k in {2,3,4}, hard-assign each patch to its most-responsible
component, take the highest-mean component, then AND with a hard score floor).
"""
from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as F

from .data import downsample_mask
from .gmm import analyze_scores, analyze_scores_torch
from .scoring import (
    ReferenceScoringContext,
    build_reference_scoring_context,
    hybrid_cluster_tbs_scores,
)

logger = logging.getLogger(__name__)


def target_grid_hw(feat_tgt_deb: torch.Tensor) -> tuple[int, int]:
    """(h, w) of the TARGET feature grid, read off the tensor itself.

    DINOv3 emits one patch token per ``patch_size``x``patch_size`` pixel block, so
    the encoder's output is already ``(H // patch_size, W // patch_size)`` — 64 at
    the default ``image_size=1024``. Reading it from the tensor tracks any
    image-size or patch-size change with no hardcoded 64.

    Deliberately not ``ctx["ha"]/["wa"]``: those are the ANCHOR (reference) grid
    dims. They equal the target's only because ``build_transform`` resizes both
    sides to the same square ``image_size`` — nothing about the target path
    guarantees it, so a non-square target or a reference encoded at another
    resolution would silently mis-shape.
    """
    return int(feat_tgt_deb.shape[-2]), int(feat_tgt_deb.shape[-1])


def build_bg_bank(feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor) -> torch.Tensor | None:
    """Concatenate background patches across references → (N_bg, C), or None.

    Note the asymmetry: an all-zero-mask reference (a dedicated background rect)
    contributes **every** one of its patches, while a positive reference
    contributes only its ``mask==0`` patches. This bank is what every penalty
    term in the scorer and the seed stage is computed against, so a badly-chosen
    background reference mis-shapes the whole score landscape, not just one stage.
    """
    S = feat_refs_deb.shape[1]
    C_feat = feat_refs_deb.shape[2]
    bg_feats = []
    for m in range(S):
        feat_m = feat_refs_deb[0, m]  # (C, Hs, Ws)
        Hs, Ws = feat_m.shape[1], feat_m.shape[2]
        if ref_masks[m].max() == 0:
            bg_feats.append(feat_m.reshape(C_feat, -1).T)  # all patches
        else:
            fg_mask_m = downsample_mask(ref_masks[m:m + 1], Hs, Ws)
            bg_patches = feat_m[:, ~fg_mask_m]
            if bg_patches.shape[1] > 0:
                bg_feats.append(bg_patches.T)
    return torch.cat(bg_feats, dim=0) if bg_feats else None


def build_fg_bank(feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor) -> torch.Tensor | None:
    """Concatenate foreground patches across references → (N_fg, C), or None.

    Mirror of :func:`build_bg_bank` on the ``mask==1`` side. Empty-mask
    references contribute nothing.
    """
    S = feat_refs_deb.shape[1]
    fg_feats = []
    for m in range(S):
        if ref_masks[m].max() == 0:
            continue
        feat_m = feat_refs_deb[0, m]  # (C, Hs, Ws)
        Hs, Ws = feat_m.shape[1], feat_m.shape[2]
        fg_mask_m = downsample_mask(ref_masks[m:m + 1], Hs, Ws)
        fg_patches = feat_m[:, fg_mask_m]
        if fg_patches.shape[1] > 0:
            fg_feats.append(fg_patches.T)
    return torch.cat(fg_feats, dim=0) if fg_feats else None


def build_candidate_context(feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor,
                            cluster_distance_threshold: float) -> ReferenceScoringContext:
    """Precompute the target-independent scoring inputs.

    The support set is foreground patches followed by background patches, with
    ``support_mask`` True over the foreground block; the background bank is that
    same background pool. Clustering the combined set (rather than the foreground
    alone) is what lets the mask select which natural clusters count as on-target.

    ``feat_refs_deb`` is (S, C, h, w).
    """
    feat_refs_deb5 = feat_refs_deb.unsqueeze(0)  # (1, S, C, h, w) for the bank builders
    C = feat_refs_deb.shape[1]
    device = feat_refs_deb.device

    def _prep(t):
        return (t.detach().float() if t is not None
                else torch.zeros((0, C), dtype=torch.float32, device=device))

    fg_t = _prep(build_fg_bank(feat_refs_deb5, ref_masks))
    # Normalized ONCE here, so consumers can skip a per-tile F.normalize of the whole
    # bank. feat_refs_deb is already L2-normalized per patch, so this is idempotent —
    # the values are unchanged, only the redundant per-tile (N_bg, C) allocation goes.
    bg_t = F.normalize(_prep(build_bg_bank(feat_refs_deb5, ref_masks)), p=2, dim=1)
    if bg_t.shape[0] == 0:
        raise ValueError(
            "hybrid_cluster_tbs requires background reference patches, but the "
            "background bank is empty (references contain no mask==0 region).")

    support_features = torch.cat([fg_t, bg_t], dim=0)
    support_mask = torch.cat([
        torch.ones(fg_t.shape[0], dtype=torch.bool, device=device),
        torch.zeros(bg_t.shape[0], dtype=torch.bool, device=device),
    ])
    return build_reference_scoring_context(
        support_features, support_mask, bg_t, cluster_distance_threshold)


AMP_DTYPES = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def locate_candidates_batch(feat_tgt_deb: torch.Tensor, scoring_ctx: ReferenceScoringContext,
                            *, beta: float, top_k: int, shield_lambda: float,
                            penalty_power: float, hybrid_alpha: float, smooth: bool,
                            min_score: float, C: int, amp_dtype: str = "none",
                            gmm_backend: str = "torch") -> tuple[list, list]:
    """Candidate masks for a whole chunk at once -> (list of (h, w) bool, list of int).

    The batched twin of :func:`locate_candidates`, and the only caller that makes the
    torch GMM worth having. Two things are amortized across the chunk:

    * **one scoring pass.** ``hybrid_cluster_tbs_scores`` is row-independent -- every
      query patch is scored against the same fixed banks -- so stacking n tiles into
      one (n*h*w, C) query is numerically identical to n separate calls, and turns n
      skinny matmuls against the background bank into one tall one.
    * **one GMM.** Per tile the fit is ~1000 launches on arrays too small to fill the
      GPU; batched it is the same launches for n times the work. Rows never mix (every
      reduction is over dim=1), so the fit stays per tile.

    ``gmm_backend="numpy"`` falls back to the per-tile host path, which is the
    reference behaviour -- see the note at the head of ``utils/gmm.py`` for how the
    two differ.

    The returned counts come from ONE ``.tolist()`` for the chunk rather than a
    ``mask.sum()`` per tile.
    """
    n = feat_tgt_deb.shape[0]
    h, w = target_grid_hw(feat_tgt_deb)

    if gmm_backend == "numpy":
        out = [locate_candidates(
            feat_tgt_deb[i:i + 1], scoring_ctx, beta=beta, top_k=top_k,
            shield_lambda=shield_lambda, penalty_power=penalty_power,
            hybrid_alpha=hybrid_alpha, smooth=smooth, min_score=min_score, C=C,
            amp_dtype=amp_dtype, return_count=True) for i in range(n)]
        return [m for m, _ in out], [c for _, c in out]
    if gmm_backend != "torch":
        raise ValueError(f"gmm_backend must be 'torch' or 'numpy', got {gmm_backend!r}")

    try:
        amp_torch_dtype = AMP_DTYPES[amp_dtype]
    except KeyError:
        raise ValueError(
            f"amp_dtype must be one of {sorted(AMP_DTYPES)}, got {amp_dtype!r}")

    query = feat_tgt_deb.permute(0, 2, 3, 1).reshape(-1, C)   # (n*h*w, C), tile-major
    if amp_torch_dtype is not None and feat_tgt_deb.is_cuda:
        amp_ctx = torch.autocast(device_type="cuda", dtype=amp_torch_dtype)
    else:
        amp_ctx = torch.autocast(device_type="cuda", enabled=False)
    with amp_ctx:
        scores = hybrid_cluster_tbs_scores(
            query, scoring_ctx, beta=beta, top_k=top_k, shield_lambda=shield_lambda,
            penalty_power=penalty_power, hybrid_alpha=hybrid_alpha)

    selected = analyze_scores_torch(
        scores.detach().reshape(n, h * w), spatial_shape=(h, w),
        smooth=smooth, min_score=min_score)
    if selected is None:  # too few points to fit — no candidates anywhere
        selected = torch.zeros((n, h * w), dtype=torch.bool, device=feat_tgt_deb.device)

    counts = selected.sum(dim=1).tolist()   # the chunk's ONLY host round-trip
    masks = [selected[i].reshape(h, w) for i in range(n)]
    return masks, [int(c) for c in counts]


def locate_candidates(feat_tgt_deb: torch.Tensor, scoring_ctx: ReferenceScoringContext,
                      *, beta: float, top_k: int, shield_lambda: float, penalty_power: float,
                      hybrid_alpha: float, smooth: bool, min_score: float,
                      C: int, amp_dtype: str = "none",
                      return_count: bool = False) -> torch.Tensor:
    """Boolean (h, w) candidate mask for one target tile.

    By default the scores run in **fp32 with autocast explicitly disabled** even
    when ``amp_downstream`` is on: reduced precision perturbs borderline patches
    across the selection boundary, and the selection here is a hard argmax over GMM
    responsibilities, so a small numeric shift flips a discrete decision.

    ``amp_dtype`` ("fp16" | "bf16") opts into that trade. The matmuls against the
    background bank are the largest per-tile work on the candidate path and scale
    with N_bg, so halving their width is the lever when a big reference set makes
    scoring — not memory — the wall. It moves candidate masks; treat a run with it
    on as a different configuration, not a faster identical one. fp16 keeps more
    mantissa than bf16 (10 bits vs 7) and cosine scores live in [-1, 1], nowhere
    near its range limit, so fp16 is the better choice of the two here.
    """
    h, w = target_grid_hw(feat_tgt_deb)
    query = feat_tgt_deb[0].reshape(C, -1).T  # (h*w, C)

    try:
        amp_torch_dtype = AMP_DTYPES[amp_dtype]
    except KeyError:
        raise ValueError(
            f"amp_dtype must be one of {sorted(AMP_DTYPES)}, got {amp_dtype!r}")

    # Enabled autocast only when asked for AND on CUDA; otherwise the disabled
    # context still has to be entered, to override an outer _downstream_amp().
    if amp_torch_dtype is not None and feat_tgt_deb.is_cuda:
        amp_ctx = torch.autocast(device_type="cuda", dtype=amp_torch_dtype)
    else:
        amp_ctx = torch.autocast(device_type="cuda", enabled=False)

    with amp_ctx:
        scores = hybrid_cluster_tbs_scores(
            query, scoring_ctx, beta=beta, top_k=top_k, shield_lambda=shield_lambda,
            penalty_power=penalty_power, hybrid_alpha=hybrid_alpha)

    s = scores.detach().to(torch.float64).cpu().numpy().ravel()
    # spatial_shape enables the pre-GMM 3x3 median smoothing: within-mode noise is
    # averaged away, at the cost of pulling patches near a real score boundary
    # toward whichever side is locally more common. The GMM assignment plus the
    # min_score floor are what gate the final selection.
    analysis = analyze_scores(s, spatial_shape=(h, w), smooth=smooth, min_score=min_score)
    selected = analysis["selected"] if analysis is not None else np.zeros(h * w, dtype=bool)
    mask = torch.as_tensor(selected.reshape(h, w), dtype=torch.bool, device=feat_tgt_deb.device)
    # ``selected`` is a host array, so its population count is already known here. Returning
    # it lets the caller branch on "no candidates" without a ``mask.sum()`` round-trip back
    # off the GPU for a fact the CPU computed moments ago. Opt-in so the single-return
    # signature every existing caller uses is untouched.
    return (mask, int(selected.sum())) if return_count else mask
