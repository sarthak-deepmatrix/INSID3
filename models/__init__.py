"""Model construction utilities for INSID3."""

import torch

from models.insid3 import INSID3

_HUB_NAMES = {
    "small": "dinov3_vits16",
    "base": "dinov3_vitb16",
    "large": "dinov3_vitl16",
    "cell_tower": "dinov3_vitl16",
}

_WEIGHTS = {
    "small": "pretrain/dinov3_vits16_pretrain_lvd1689m-08c60483.pth",
    "base": "pretrain/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "large": "dinov3-models/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth",
    "cell-tower":"models/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
}


def _build_encoder(model_size: str = "large"):
    # PyTorch 2.6 changed load_state_dict_from_url's weights_only default to
    # True; the dinov3 hub calls it without weights_only=False, so force it.
    _orig = torch.hub.load_state_dict_from_url
    torch.hub.load_state_dict_from_url = lambda *a, **kw: _orig(*a, **{**kw, "weights_only": False})
    try:
        return torch.hub.load(
            "facebookresearch/dinov3",
            _HUB_NAMES[model_size],
            weights=_WEIGHTS[model_size],
        )
    finally:
        torch.hub.load_state_dict_from_url = _orig


def build_insid3(
    *,
    model_size: str = "large",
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
    encoder = _build_encoder(model_size)
    model = INSID3(
        encoder=encoder,
        image_size=image_size,
        svd_components=svd_components,
        tau=tau,
        merge_threshold=merge_threshold,
        mask_refiner=mask_refiner,
        resize_to_orig_size=resize_to_orig_size,
        device=device,
        candidate_method=candidate_method,
        bg_beta=bg_beta,
        bg_gamma=bg_gamma,
        bg_top_k=bg_top_k,
        voting_method=voting_method,
        voting_bg_beta=voting_bg_beta,
        voting_gmm_offset=voting_gmm_offset,
        amp_dtype=amp_dtype,
        backward_matcher=backward_matcher,
        cluster_workers=cluster_workers,
        amp_downstream=amp_downstream,
    )
    for param in model.parameters():
        param.requires_grad = False
    return model


def maybe_compile_encoder(model, device: str, compile_encoder: bool, compile_mode: str = "default"):
    """torch.compile the encoder in place when requested (CUDA only). Tile shapes are
    static (image_size²); only the batch dim varies, so recompiles are bounded. The
    first forward triggers compilation — warm up before timing."""
    if compile_encoder and str(device).startswith("cuda"):
        model.encoder = torch.compile(model.encoder, mode=compile_mode)
    return model


def build_insid3_from_args(args):
    return build_insid3(
        model_size=args.model_size,
        image_size=args.image_size,
        svd_components=int(args.svd_comps),
        tau=args.tau,
        merge_threshold=args.merge_thresh,
        mask_refiner='crf' if getattr(args, 'crf_mask_refinement', False) else 'bilinear',
        resize_to_orig_size=False,
        device=args.device,
        candidate_method=getattr(args, 'candidate_method', 'vote'),
        bg_beta=args.bg_beta,
        bg_gamma=args.bg_gamma,
        bg_top_k=args.bg_top_k,
        voting_method=getattr(args, 'voting_method', 'fixed'),
        voting_bg_beta=float(getattr(args, 'voting_bg_beta', 1.0)),
        voting_gmm_offset=getattr(args, 'voting_gmm_offset', None),
        amp_dtype=getattr(args, 'amp_dtype', 'none'),
        backward_matcher=getattr(args, 'backward_matcher', 'exact'),
        cluster_workers=int(getattr(args, 'cluster_workers', 0)),
        amp_downstream=bool(getattr(args, 'amp_downstream', False)),
    )