"""Model construction utilities for INSID3."""

import torch

from .insid3 import INSID3, SeedParams

_HUB_NAMES = {
    "small": "dinov3_vits16",
    "base": "dinov3_vitb16",
    "large": "dinov3_vitl16",
}

# Repo-relative default weight paths. The pipeline rewrites these from its
# configured model_dir before building.
_WEIGHTS = {
    "small": "pretrain/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "base": "pretrain/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "large": "dinov3-models/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth",
}

VALID_MODEL_SIZES = tuple(_HUB_NAMES)


def _build_encoder(model_size: str = "large"):
    if model_size not in _HUB_NAMES:
        raise ValueError(
            f"model_size must be one of {list(VALID_MODEL_SIZES)}, got {model_size!r}")
    # PyTorch 2.6 changed load_state_dict_from_url's weights_only default to True;
    # the dinov3 hub calls it without weights_only=False, so force it back. Global
    # mutation, restored in the finally.
    _orig = torch.hub.load_state_dict_from_url
    torch.hub.load_state_dict_from_url = lambda *a, **kw: _orig(*a, **{**kw, "weights_only": False})
    try:
        return torch.hub.load("facebookresearch/dinov3", _HUB_NAMES[model_size],
                              weights=_WEIGHTS[model_size])
    finally:
        torch.hub.load_state_dict_from_url = _orig


def build_insid3(
    *,
    model_size: str = "large",
    image_size: int = 1024,
    svd_components: int = 500,
    target_cluster_distance_threshold: float = 0.5,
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
    scoring_chunk_size: int = 512,
) -> INSID3:
    """Build a frozen INSID3 model. Keyword-only — every argument is a tunable."""
    model = INSID3(
        encoder=_build_encoder(model_size),
        image_size=image_size,
        svd_components=svd_components,
        target_cluster_distance_threshold=target_cluster_distance_threshold,
        resize_to_orig_size=resize_to_orig_size,
        nearest_mask_upsample=nearest_mask_upsample,
        device=device,
        cluster_distance_threshold=cluster_distance_threshold,
        purify_min_population=purify_min_population,
        purify_distance_threshold=purify_distance_threshold,
        amp_candidate=amp_candidate,
        gmm_backend=gmm_backend,
        hybrid_cluster_tbs_smooth=hybrid_cluster_tbs_smooth,
        analyze_scores_min_score=analyze_scores_min_score,
        seed_params=seed_params,
        amp_encoder=amp_encoder,
        cluster_workers=cluster_workers,
        amp_downstream=amp_downstream,
        amp_clustering=amp_clustering,
        normalization=normalization,
        scoring_chunk_size=scoring_chunk_size,
    )
    for param in model.parameters():
        param.requires_grad = False
    return model


def maybe_compile_encoder(model, device: str, compile_encoder: bool, compile_mode: str = "default"):
    """torch.compile the encoder in place when requested (CUDA only).

    Tile shapes are static (image_size**2); only the batch dim varies, so
    recompiles are bounded. The first forward triggers compilation — warm up
    before timing.
    """
    if compile_encoder and str(device).startswith("cuda"):
        model.encoder = torch.compile(model.encoder, mode=compile_mode)
    return model
