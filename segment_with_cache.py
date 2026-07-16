"""Cache-aware INSID3 segmentation for fast hyperparameter preview.

The encoder forward over reference + target tiles is the dominant cost of an
INSID3 run, yet the knobs a user tunes — ``bg_beta``/``bg_gamma`` and (for
internal tests) ``bg_top_k``/``target_cluster_distance_threshold``/``merge_threshold`` plus the postprocess
list — only affect the cheap post-encode math. This module encodes ONCE, caches
the features, then regenerates masks from them with no further encoder calls, so
a slider can re-render a small fixed target in well under a second.

It lives inside the INSID3 package so it can use the model's internal seams
(``_build_reference_context`` / ``_extract_features_2d`` / ``_debias_2d`` /
``_segment_with_context``) without modifying any existing INSID3 file. The main
repo builds the model + resolves cache paths and drives this class.

svd_comps is treated as fixed (part of the feature cache key), so the debiased
features stay valid and are cached directly rather than recomputed per render.
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Version sentinel: printed once on import so you can confirm the RUNNING process
# loaded this file (and not a stale copy / .pyc on another machine). If you don't see
# "BUILD crf-images-dir-v2" in the logs, the deployed segment_with_cache.py is stale —
# sync it and clear __pycache__.
logger.info("segment_with_cache BUILD crf-images-dir-v2 loaded from %s", __file__)


class CachedSegmenter:
    """Encode-once / render-many wrapper around a built INSID3 model.

    Args:
        model: a built INSID3 model (already ``.to(device).eval()``).
        ref_pairs: list of (image_path, mask_path) reference pairs.
        target_tiles: list of (cell_name, image_path) target tiles to preview.
        ref_ctx_path: where the reference context tensor is cached.
        tgt_feat_dir: directory holding per-tile cached target features.
        cache_ref_features / cache_target_features: persistence toggles.
    """

    def __init__(
        self,
        model,
        ref_pairs: list[tuple[str, str]],
        target_tiles: list[tuple[str, str]],
        *,
        ref_ctx_path: str | Path | None = None,
        tgt_feat_dir: str | Path | None = None,
        cache_ref_features: bool = True,
        cache_target_features: bool = False,
    ):
        self.model = model
        self.device = model.device
        self.ref_pairs = ref_pairs
        self.target_tiles = target_tiles
        self.ref_ctx_path = Path(ref_ctx_path) if ref_ctx_path else None
        self.tgt_feat_dir = Path(tgt_feat_dir) if tgt_feat_dir else None
        self.cache_ref_features = cache_ref_features
        self.cache_target_features = cache_target_features

        self._ctx: dict | None = None
        self._mem: dict[str, dict] = {}  # in-memory target feats: keeps the slider fast even with disk cache off
        self.encode_calls = 0  # bumped on every encoder forward — lets tests prove zero re-encodes

    # ──────── Warm: encode references + targets once ────────

    @torch.no_grad()
    def warm(self) -> None:
        """Populate (or load) the reference context and target features."""
        self._ctx = self._load_or_build_ref_ctx()
        if self.cache_target_features:
            for name, img_path in self.target_tiles:
                self._load_or_build_tgt_feats(name, img_path)

    @torch.no_grad()
    def _load_or_build_ref_ctx(self) -> dict:
        if self.ref_ctx_path and self.ref_ctx_path.exists():
            logger.info("Loading cached reference context %s", self.ref_ctx_path)
            from reference_bundle import unwrap_ctx

            # Accepts both a bare ref_ctx.pt and a portable reference bundle
            # (export/merge output dropped in as ref_ctx_path).
            loaded = torch.load(self.ref_ctx_path, map_location="cpu", weights_only=False)
            return _to_device(unwrap_ctx(loaded), self.device)

        m = self.model
        m.reset_state()
        for img_path, mask_path in self.ref_pairs:
            m.set_reference(img_path, mask_path)
        self.encode_calls += 1
        ctx = m._build_reference_context(m._ref_images, m._ref_masks)
        m.reset_state()

        if self.cache_ref_features and self.ref_ctx_path:
            self.ref_ctx_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(_to_device(ctx, "cpu"), self.ref_ctx_path)
            logger.info("Cached reference context → %s", self.ref_ctx_path)
        return ctx

    @torch.no_grad()
    def _load_or_build_tgt_feats(self, name: str, img_path: str) -> dict:
        """Return {'feat_tgt', 'feat_tgt_deb'} for a tile, from cache or encoder.

        Features are stored fp16 to halve disk; downstream INSID3 math runs in
        fp32, so they're cast back on load.
        """
        if name in self._mem:
            return self._mem[name]

        path = self.tgt_feat_dir / f"{name}.pt" if self.tgt_feat_dir else None
        if path and path.exists():
            d = torch.load(path, map_location="cpu")
            feats = {k: d[k].float().to(self.device) for k in ("feat_tgt", "feat_tgt_deb")}
            self._mem[name] = feats
            return feats

        m = self.model
        m.set_target(img_path)  # sets m._tgt_image + m._orig_tgt_size
        self.encode_calls += 1
        feat_tgt = F.normalize(m._extract_features_2d(m._tgt_image), p=2, dim=1)  # (1, C, h, w)
        feat_tgt_deb = m._debias_2d(feat_tgt)
        feats = {"feat_tgt": feat_tgt, "feat_tgt_deb": feat_tgt_deb}
        self._mem[name] = feats

        if self.cache_target_features and path:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.half().cpu() for k, v in feats.items()}, path)
        return feats

    # ──────── Render: regenerate masks from cached features ────────

    @torch.no_grad()
    def render(
        self,
        beta: float,
        gamma: float,
        *,
        top_k: int | None = None,
        target_cluster_distance_threshold: float | None = None,
        merge_thresh: float | None = None,
        out_dir: str | Path | None = None,
        postprocess: list | None = None,
    ) -> dict[str, "Image.Image"]:
        """Regenerate per-tile masks for the given hyperparameters — no encoder.

        beta/gamma are the user-facing knobs; top_k/target_cluster_distance_threshold/
        merge_thresh default to the model's current values (internal-test knobs). When out_dir is given,
        masks are written as cell_*.png and the optional postprocess filter list
        is applied in place. Returns {cell_name: PIL mask} at original tile size.
        """
        if self._ctx is None:
            self.warm()
        m = self.model
        m.bg_beta = beta
        m.bg_gamma = gamma
        if top_k is not None:
            m.bg_top_k = top_k
        if target_cluster_distance_threshold is not None:
            m.target_cluster_distance_threshold = target_cluster_distance_threshold
        if merge_thresh is not None:
            m.merge_threshold = merge_thresh

        from PIL import Image

        out = Path(out_dir) if out_dir else None
        if out:
            out.mkdir(parents=True, exist_ok=True)

        masks: dict[str, Image.Image] = {}
        for name, img_path in self.target_tiles:
            feats = self._load_or_build_tgt_feats(name, img_path)
            m.set_target(img_path)  # refresh _tgt_image + _orig_tgt_size for _finalize_mask
            pred = m._segment_with_context(
                feats["feat_tgt"], feats["feat_tgt_deb"], m._tgt_image, self._ctx
            )
            mask_np = (pred.cpu().numpy() * 255).astype("uint8")
            mask_pil = Image.fromarray(mask_np, mode="L").resize(
                (m._orig_tgt_size[1], m._orig_tgt_size[0]), Image.NEAREST
            )
            masks[name] = mask_pil
            if out:
                _write_png(out / f"{name}.png", mask_pil)

        if out and postprocess:
            from utils.mask_processor import MaskFilterPipeline

            # Pass the source images dir so image-aware filters (CRF, watershed) actually
            # run — CRFFilter returns the mask unchanged when image is None. The target
            # tile PNGs share the mask filenames (cell_*.png), matched by apply_dir.
            src_images_dir = Path(self.target_tiles[0][1]).parent if self.target_tiles else None
            filter_names = [fc.get("name") for fc in postprocess]
            logger.info(
                "Postprocess: applying %d filter(s) %s to masks in %s (source images: %s)",
                len(postprocess), filter_names, out, src_images_dir,
            )
            MaskFilterPipeline.from_config(postprocess).apply_dir(out, src_images_dir)
        elif out:
            logger.info("Postprocess: none (postprocess=%r) — masks written raw, no CRF", postprocess)
        return masks


# ──────── helpers ────────

def _to_device(obj, device):
    """Recursively move tensors in a (possibly nested) ctx dict to a device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device) for v in obj)
    return obj


def _write_png(path, pil_img) -> None:
    """FUSE-safe single-write PNG (mirrors segment_pipeline.write_mask_png)."""
    import io

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    Path(path).write_bytes(buf.getvalue())
