"""Mask upsampling.

CRF refinement deliberately lives outside the model: the pipeline's
MaskFilterPipeline runs it as a post-processing stage, where it can be tuned
per-run without rebuilding the model.
"""

import torch
import torch.nn.functional as F


def upsample_mask(mask: torch.Tensor, H: int, W: int, mode: str = "bilinear") -> torch.Tensor:
    """Upsample a feature-resolution binary mask to (H, W).

    ``mode='bilinear'`` (default, historical) smooths the mask then re-binarizes at
    0.5. ``mode='nearest'`` keeps the hard patch-block boundaries — no interpolation
    blur — for callers that disable the bilinear post-processing to preserve finer
    detail. Both re-threshold at 0.5 (a no-op for nearest, whose values stay 0/1).
    """
    if mode == "nearest":
        up = F.interpolate(mask[None, None].float(), size=(H, W), mode="nearest")
    else:
        up = F.interpolate(mask[None, None].float(), size=(H, W),
                           mode="bilinear", align_corners=False)
    return up[0, 0] > 0.5
