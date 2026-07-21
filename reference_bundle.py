"""Portable INSID3 reference bundles: export / merge / inspect.

A *reference bundle* is a self-describing, relocatable snapshot of the encoded
reference side of an INSID3 episode — the same payload ``encode_reference_core``
produces (``feat_refs_deb`` / ``ref_masks`` / ``ref_prototype``), wrapped with the
encode ``fingerprint`` that produced it and a ``provenance`` trail. Unlike the
internal ``ref_ctx.pt`` under ``<cache_dir>/features/…`` (keyed by an opaque hash,
with no self-description), a bundle can be copied between machines/runs and is
validated against the encoder before use.

Two operations matter:

* **export** — encode a set of (image, mask) reference pairs once and save a bundle.
* **merge** — concatenate the *full per-patch* features of several bundles along the
  reference axis and recompute the prototype. This is exact: the merged bundle is
  identical to having passed all references in one ``segment()`` call, because the
  scoring path reads the full ``feat_refs_deb``, not just the prototype. Merge needs
  no GPU/encoder.

CLI (run from the INSID3/ directory, like the other scripts)::

    python reference_bundle.py merge a.pt b.pt -o merged.pt
    python reference_bundle.py export --ref img1.png mask1.png --ref img2.png mask2.png -o out.pt
    python reference_bundle.py wrap features/.../ref_ctx.pt -o portable.pt
    python reference_bundle.py info merged.pt
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

BUNDLE_KIND = "insid3_reference_bundle"
BUNDLE_VERSION = 1
# Keys mirror ai-dino's utils/cache.encode_fingerprint so the two keying schemes agree.
FINGERPRINT_KEYS = ("model_size", "image_size", "amp_dtype", "svd_comps")
_CTX_TENSOR_KEYS = ("feat_refs_deb", "ref_masks", "ref_prototype")


@dataclass
class Bundle:
    """An in-memory reference bundle.

    ``ctx`` is the exact dict ``_segment_with_context`` consumes. ``fingerprint`` is
    the encode fingerprint (``None`` for a legacy bare ``ref_ctx.pt``). ``provenance``
    records where the references came from, concatenated across merges.
    """
    ctx: dict
    fingerprint: dict | None = None
    provenance: list = field(default_factory=list)
    version: int = BUNDLE_VERSION


# ──────── save / load ────────

def _to_cpu(obj):
    """Recursively move tensors to CPU so bundles never pin a CUDA device."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def save_bundle(path, ctx: dict, fingerprint: dict | None = None,
                provenance: list | None = None) -> None:
    """Write a portable reference bundle to ``path``."""
    payload = {
        "kind": BUNDLE_KIND,
        "version": BUNDLE_VERSION,
        "fingerprint": dict(fingerprint) if fingerprint else None,
        "provenance": list(provenance or []),
        "ctx": _to_cpu(ctx),
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, p)
    logger.info("Wrote reference bundle → %s (S=%d)", p, int(ctx["S"]))


def load_bundle(path, map_location="cpu") -> Bundle:
    """Load a bundle, accepting both the wrapped format and a legacy bare ``ref_ctx.pt``."""
    obj = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(obj, dict) and obj.get("kind") == BUNDLE_KIND:
        return Bundle(
            ctx=obj["ctx"],
            fingerprint=obj.get("fingerprint"),
            provenance=obj.get("provenance", []),
            version=int(obj.get("version", 0)),
        )
    # Legacy bare context (the internal ref_ctx.pt): no header, treat fingerprint as unknown.
    if isinstance(obj, dict) and all(k in obj for k in _CTX_TENSOR_KEYS):
        n = int(obj.get("S", obj["feat_refs_deb"].shape[0]))
        return Bundle(
            ctx=obj,
            fingerprint=None,
            provenance=[{"source": str(path), "n_refs": n, "ref_key": None}],
        )
    raise ValueError(f"{path} is not an INSID3 reference bundle or ref_ctx.pt")


def unwrap_ctx(obj) -> dict:
    """Return the bare ctx dict from an already-loaded bundle-or-legacy object.

    Used by callers (e.g. CachedSegmenter) that ``torch.load`` the file themselves.
    """
    if isinstance(obj, dict) and obj.get("kind") == BUNDLE_KIND:
        return obj["ctx"]
    return obj


# ──────── compatibility ────────

def _check_mergeable(bundles: list[Bundle]) -> None:
    """Reject merges across incompatible encoders or feature geometries."""
    fps = [b.fingerprint for b in bundles if b.fingerprint is not None]
    for fp in fps[1:]:
        if fp != fps[0]:
            raise ValueError(
                f"incompatible encode fingerprints — refusing to merge:\n  {fps[0]}\n  {fp}"
            )
    ref = bundles[0].ctx
    for b in bundles[1:]:
        for k in ("C", "h", "w"):
            if int(b.ctx[k]) != int(ref[k]):
                raise ValueError(
                    f"incompatible feature geometry on '{k}': {ref[k]} vs {b.ctx[k]}"
                )
        if b.ctx["ref_masks"].shape[-2:] != ref["ref_masks"].shape[-2:]:
            raise ValueError("incompatible reference-mask resolution between bundles")


def assert_compatible_with_model(bundle: Bundle, model) -> None:
    """Raise if a bundle's encode params can't match the model that will consume it.

    Only the load-breaking dims are checked (``image_size`` shapes the masks/positional
    basis, ``svd_comps`` shapes the debiasing basis); a legacy bundle with no
    fingerprint is allowed through with a warning.
    """
    fp = bundle.fingerprint
    if fp is None:
        logger.warning("Reference bundle has no fingerprint — cannot verify encoder match.")
        return
    mismatches = []
    if int(fp.get("image_size", -1)) != int(model.image_size):
        mismatches.append(f"image_size {fp.get('image_size')} != model {model.image_size}")
    if int(fp.get("svd_comps", -1)) != int(model.svd_components):
        mismatches.append(f"svd_comps {fp.get('svd_comps')} != model {model.svd_components}")
    if mismatches:
        raise ValueError("reference bundle incompatible with model: " + "; ".join(mismatches))


# ──────── merge ────────

def merge_bundles(in_paths: list, out_path) -> dict:
    """Merge reference bundles by concatenating per-patch features and recomputing the prototype."""
    if len(in_paths) < 2:
        raise ValueError("merge needs at least two input bundles")
    bundles = [load_bundle(p) for p in in_paths]
    _check_mergeable(bundles)

    feat = torch.cat([b.ctx["feat_refs_deb"] for b in bundles], dim=0)   # (ΣS, C, h, w)
    masks = torch.cat([b.ctx["ref_masks"] for b in bundles], dim=0)      # (ΣS, 1, H, W)

    # Single source of truth — identical math to the model's reference encode path.
    from .utils.clustering import compute_ref_prototype
    proto = compute_ref_prototype(feat, masks)

    S, C, h, w = feat.shape
    ctx = {"S": int(S), "C": int(C), "h": int(h), "w": int(w),
           "feat_refs_deb": feat, "ref_masks": masks, "ref_prototype": proto}

    fingerprint = next((b.fingerprint for b in bundles if b.fingerprint), None)
    provenance = [entry for b in bundles for entry in (b.provenance or [])]
    save_bundle(out_path, ctx, fingerprint, provenance)
    return ctx


# ──────── export (encode refs → bundle) ────────

def fingerprint_from_args(args) -> dict:
    """Encode fingerprint for the params that change the encoder features."""
    return {
        "model_size": args.model_size,
        "image_size": int(args.image_size),
        "amp_dtype": getattr(args, "amp_dtype", "none"),
        "svd_comps": int(args.svd_comps),
    }


def build_bundle_from_refs(ref_pairs: list, args, out_path) -> dict:
    """Encode (image, mask) reference pairs once and save a portable bundle.

    Only the encode-fingerprint parameters (model_size / image_size / svd_comps /
    amp_dtype) affect what is saved — a bundle holds the encoded reference core,
    not anything derived from the scoring knobs. See
    ``INSID3.models.insid3.INSID3.derive_reference_context``.
    """
    from .models import build_insid3

    model = build_insid3(
        model_size=args.model_size,
        image_size=int(args.image_size),
        svd_components=int(args.svd_comps),
        amp_dtype=getattr(args, "amp_dtype", "none"),
        device=args.device,
        normalization=getattr(args, "normalization", "sat"),
    )
    model.to(args.device).eval()
    model.reset_state()
    for img_path, mask_path in ref_pairs:
        model.set_reference(img_path, mask_path)
    ctx = model.encode_reference_core()

    provenance = [
        {"source": f"{img}|{mask}", "n_refs": 1, "ref_key": None}
        for img, mask in ref_pairs
    ]
    save_bundle(out_path, ctx, fingerprint_from_args(args), provenance)
    return ctx


def wrap_cached(ref_ctx_path, out_path, fingerprint: dict | None = None) -> dict:
    """Promote an internal ``ref_ctx.pt`` into a portable bundle without re-encoding."""
    b = load_bundle(ref_ctx_path)
    save_bundle(out_path, b.ctx, fingerprint or b.fingerprint, b.provenance)
    return b.ctx


# ──────── CLI ────────

def _export_namespace(a: argparse.Namespace) -> argparse.Namespace:
    """The subset of args ``build_bundle_from_refs`` reads — the encode-fingerprint
    parameters. Nothing about the scoring path affects an exported bundle."""
    return argparse.Namespace(
        model_size=a.model_size,
        image_size=a.image_size,
        svd_comps=a.svd_comps,
        amp_dtype=a.amp_dtype,
        device=a.device,
    )


def _print_info(path) -> None:
    b = load_bundle(path)
    c = b.ctx
    feat = c["feat_refs_deb"]
    print(f"path:        {path}")
    print(f"version:     {b.version}")
    print(f"fingerprint: {b.fingerprint}")
    print(f"refs (S):    {int(c['S'])}")
    print(f"feature dim: C={int(c['C'])}  grid={int(c['h'])}x{int(c['w'])}")
    print(f"feat_refs_deb: {tuple(feat.shape)} {feat.dtype}")
    print(f"ref_masks:     {tuple(c['ref_masks'].shape)} {c['ref_masks'].dtype}")
    print(f"ref_prototype: {tuple(c['ref_prototype'].shape)}")
    print(f"provenance ({len(b.provenance)}):")
    for entry in b.provenance:
        print(f"  - {entry}")


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        "INSID3 reference bundles", description="Export, merge, and inspect portable reference bundles."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_merge = sub.add_parser("merge", help="Merge bundles by concatenating per-patch features.")
    p_merge.add_argument("inputs", nargs="+", help="Input bundle paths (>= 2).")
    p_merge.add_argument("-o", "--out", required=True, help="Output bundle path.")

    p_export = sub.add_parser("export", help="Encode reference (image, mask) pairs into a bundle.")
    p_export.add_argument("--ref", action="append", nargs=2, metavar=("IMG", "MASK"),
                          required=True, help="A reference image and its mask; repeatable.")
    p_export.add_argument("-o", "--out", required=True, help="Output bundle path.")
    p_export.add_argument("--model-size", default="large", choices=["small", "base", "large"])
    p_export.add_argument("--image-size", type=int, default=1024)
    p_export.add_argument("--svd-comps", type=int, default=500)
    p_export.add_argument("--amp-dtype", default="none", choices=["none", "bf16"])
    p_export.add_argument("--device", default="cuda")

    p_wrap = sub.add_parser("wrap", help="Promote an internal ref_ctx.pt to a portable bundle.")
    p_wrap.add_argument("ref_ctx", help="Path to an existing ref_ctx.pt.")
    p_wrap.add_argument("-o", "--out", required=True, help="Output bundle path.")
    p_wrap.add_argument("--fingerprint", help="JSON encode-fingerprint to attach (optional).")

    p_info = sub.add_parser("info", help="Print a bundle's header, shapes, and provenance.")
    p_info.add_argument("bundle", help="Bundle path.")

    args = parser.parse_args(argv)

    if args.command == "merge":
        merge_bundles(args.inputs, args.out)
    elif args.command == "export":
        build_bundle_from_refs([tuple(r) for r in args.ref], _export_namespace(args), args.out)
    elif args.command == "wrap":
        fp = json.loads(args.fingerprint) if args.fingerprint else None
        wrap_cached(args.ref_ctx, args.out, fp)
    elif args.command == "info":
        _print_info(args.bundle)


if __name__ == "__main__":
    main()
