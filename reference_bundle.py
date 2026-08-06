"""Portable INSID3 reference bundles: export / merge / inspect.

A *reference bundle* is a self-describing, relocatable snapshot of the reference
side of an INSID3 episode: the encoded core ``encode_reference_core`` produces
(``feat_refs_deb`` / ``ref_masks`` / ``ref_prototype``), plus the *derived* context
``derive_reference_context`` adds (the clustered anchors and the background bank),
wrapped with the encode ``fingerprint`` that produced it and a ``provenance`` trail.
A bundle can be copied between machines and runs, and is always validated against
the encoder before use: the fingerprint is mandatory, so an unverifiable bundle is
rejected at load rather than silently trusted.

**Why the derived context is in here.** Everything ``derive_reference_context``
computes depends only on the references, never on the target — but it is the most
expensive CPU work in the reference path (two agglomerative clusterings, one of them
uncapped), and the target side used to redo it on every run, i.e. once per
target×class. Carrying it means the encode pays it once. It cannot simply be baked
in unconditionally, though, because it also depends on four knobs a target run is
free to change; so the bundle records the knobs it used
(``DERIVED_PARAM_KEYS``) and the consumer reuses the block only when they match:

* :func:`pack_derived` flattens the derived context for serialization,
* :func:`restore_derived` rebuilds it and reports whether it was usable.

A ``False`` from ``restore_derived`` (a v1 bundle, or different knobs) is a cache
miss, not an error — the caller falls back to ``model.derive_reference_context``,
which is the same code that produced the block, so hit and miss cannot diverge.

Three operations matter:

* **export** — encode a set of (image, mask) reference pairs once and save a bundle.
* **merge** — concatenate the *full per-patch* features of several bundles along the
  reference axis and recompute the prototype. This is exact: the merged bundle is
  identical to having passed all references in one ``segment()`` call, because the
  scoring path reads the full ``feat_refs_deb``, not just the prototype. Merge needs
  no GPU/encoder, and therefore drops the derived block (see :func:`merge_bundles`).
* **info** — print a bundle's header, shapes and provenance.

CLI (run from the INSID3/ directory, like the other scripts)::

    python reference_bundle.py merge a.pt b.pt -o merged.pt
    python reference_bundle.py export --ref img1.png mask1.png --ref img2.png mask2.png -o out.pt
    python reference_bundle.py info merged.pt
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

BUNDLE_KIND = "insid3_reference_bundle"
# v2 adds the optional ctx["derived"] block (see pack_derived). v1 bundles still
# load: restore_derived keys off the block's presence, not the version number, so an
# old bundle is simply a cache miss.
BUNDLE_VERSION = 2
# Keys mirror ai-dino's utils/cache.encode_fingerprint so the two keying schemes agree.
FINGERPRINT_KEYS = ("model_size", "image_size", "amp_encoder", "svd_comps")

# The knobs the DERIVED block depends on. Deliberately separate from
# FINGERPRINT_KEYS, and deliberately NOT checked by assert_compatible_with_model:
# a fingerprint mismatch means the features themselves are wrong and is fatal,
# whereas these only decide whether the cached clustering is reusable. Mismatch is
# a cache miss that re-derives, never an error.
#
# amp_clustering earns its place despite not being a threshold: it is a
# PROCESS-WIDE switch (utils/clustering.set_cluster_matmul_dtype) that moves cluster
# labels discretely, so a block clustered in bf16 is not the block an fp32 run would
# have built.
DERIVED_PARAM_KEYS = ("cluster_distance_threshold", "purify_distance_threshold",
                      "purify_min_population", "amp_clustering")


@dataclass
class Bundle:
    """An in-memory reference bundle.

    ``ctx`` is the encoded reference core, optionally carrying the derived
    ``"derived"`` block (v2+). ``fingerprint`` records the encode parameters and is
    always present — a bundle without one cannot be verified against the model that
    consumes it, so it is rejected at load rather than passed through unchecked.
    ``provenance`` records where the references came from, concatenated across
    merges.
    """
    ctx: dict
    fingerprint: dict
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


def save_bundle(path, ctx: dict, fingerprint: dict,
                provenance: list | None = None) -> None:
    """Write a portable reference bundle to ``path``."""
    if not fingerprint:
        raise ValueError("a reference bundle requires an encode fingerprint")
    payload = {
        "kind": BUNDLE_KIND,
        "version": BUNDLE_VERSION,
        "fingerprint": dict(fingerprint),
        "provenance": list(provenance or []),
        "ctx": _to_cpu(ctx),
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, p)
    logger.info("Wrote reference bundle → %s (S=%d)", p, int(ctx["S"]))


def load_bundle(path, map_location="cpu") -> Bundle:
    """Load a wrapped reference bundle. Anything else is rejected."""
    obj = torch.load(path, map_location=map_location, weights_only=False)
    if not (isinstance(obj, dict) and obj.get("kind") == BUNDLE_KIND):
        raise ValueError(f"{path} is not an INSID3 reference bundle")
    fingerprint = obj.get("fingerprint")
    if not fingerprint:
        raise ValueError(
            f"{path} carries no encode fingerprint, so it cannot be checked against the "
            "model that would consume it. Re-encode it with process_input.py.")
    return Bundle(
        ctx=obj["ctx"],
        fingerprint=fingerprint,
        provenance=obj.get("provenance", []),
        version=int(obj.get("version", 0)),
    )


# ──────── derived context (the cached reference clustering) ────────

def _normalize_derived_params(params: dict) -> dict:
    """Canonical form of the derive knobs, so equality is exact and JSON-stable.

    Casting matters: a config may hand over ``0`` where the default is ``0.0``, or a
    numpy scalar out of a tuned sweep. Comparing normalized dicts keeps the cache
    from missing on a spelling of the same number.
    """
    return {
        "cluster_distance_threshold": float(params["cluster_distance_threshold"]),
        "purify_distance_threshold": float(params["purify_distance_threshold"]),
        "purify_min_population": float(params["purify_min_population"]),
        "amp_clustering": bool(params["amp_clustering"]),
    }


def derived_params_from_model(model) -> dict:
    """The derive knobs a built model will actually use (set in ``INSID3.__init__``)."""
    return _normalize_derived_params({k: getattr(model, k) for k in DERIVED_PARAM_KEYS})


def derived_params_from_args(args) -> dict:
    """The derive knobs an encode run was configured with.

    Plain attribute access, unlike ``fingerprint_from_args``' tolerance for a missing
    ``amp_encoder``: a caller that forgets one of these would otherwise bake anchors
    clustered at a *default* threshold into a bundle that claims another, and every
    consumer would trust it. Failing here is the better error.
    """
    return _normalize_derived_params({k: getattr(args, k) for k in DERIVED_PARAM_KEYS})


def pack_derived(ctx: dict, params: dict) -> None:
    """Flatten a derived reference context into ``ctx["derived"]``, in place.

    Stores plain tensors rather than the ``ReferenceScoringContext`` dataclass on
    purpose. Two reasons, both practical:

    1. ``_to_cpu`` here and ``_to_device`` on the consuming side recurse only
       tensors/dict/list/tuple. A dataclass would sail through both **unmoved** —
       saved still pinned to CUDA, or loaded and left on the CPU while the rest of
       the context moved to the GPU.
    2. Pickling the dataclass would tie the on-disk bundle to that class's import
       path, so moving or renaming it would break every existing bundle.

    ``seed_bg_bank`` is dropped rather than stored: it is an *alias* of
    ``scoring_ctx.bg_bank`` (see ``INSID3.derive_reference_context``), and ``_to_cpu``
    does not preserve aliasing, so keeping both keys would write — and later load —
    two full copies of a bank that is nearly the size of the reference features
    themselves. ``restore_derived`` re-establishes the alias.
    """
    scoring_ctx = ctx.pop("scoring_ctx")
    ctx.pop("seed_bg_bank", None)  # alias of scoring_ctx.bg_bank; stored once below
    # Derivable from global_mean + bg_bank in one matvec, so it is recomputed by
    # restore_derived rather than stored. Dropping it keeps the payload — and the set of
    # keys an older reader expects — unchanged, so the bundle format does not move.
    ctx.pop("seed_global_bg", None)
    ctx["derived"] = {
        "params": _normalize_derived_params(params),
        "centroids": scoring_ctx.centroids,
        "ref_mean": scoring_ctx.ref_mean,
        "bg_bank": scoring_ctx.bg_bank,
        "shield_per_bg": scoring_ctx.shield_per_bg,
        "valid_centroids": ctx.pop("valid_centroids"),
        "global_mean": ctx.pop("global_mean"),
    }


def restore_derived(ctx: dict, model) -> bool:
    """Rebuild the derived reference context from a bundle. True when it was reused.

    Returns ``False`` — a cache miss, not an error — when the bundle predates the
    derived block (v1), when it is malformed, or when it was clustered with different
    knobs than *this* run configured. The caller then falls back to
    ``model.derive_reference_context(ctx)``, which is the very code that produced the
    block, so a hit and a miss cannot produce different segmentations.

    The block is popped either way. On a miss that matters: leaving it in ``ctx``
    would keep a stale ``bg_bank`` — nearly a second copy of the reference features —
    resident on the GPU for the whole target run, next to the one the re-derive
    builds.
    """
    derived = ctx.pop("derived", None)
    if not derived:
        return False

    want = derived_params_from_model(model)
    try:
        have = _normalize_derived_params(derived["params"])
    except (KeyError, TypeError, ValueError):
        logger.warning("Reference bundle's derived block has unreadable params — re-deriving.")
        return False
    if have != want:
        differing = {k: (have[k], want[k]) for k in want if have[k] != want[k]}
        logger.info("Derived reference context was built with different knobs %s — re-deriving.",
                    {k: f"bundle={b} run={r}" for k, (b, r) in differing.items()})
        return False

    from .utils.scoring import ReferenceScoringContext, compute_global_bg

    # Guarded like the params read above: a block missing a tensor is a bundle written
    # by some other tool, and re-deriving is strictly better than dying on a KeyError
    # when the inputs to rebuild it are right here in ctx.
    try:
        bg_bank = derived["bg_bank"]
        scoring_ctx = ReferenceScoringContext(
            centroids=derived["centroids"],
            ref_mean=derived["ref_mean"],
            bg_bank=bg_bank,
            shield_per_bg=derived["shield_per_bg"],
        )
        valid_centroids, global_mean = derived["valid_centroids"], derived["global_mean"]
    except (KeyError, TypeError):
        logger.warning("Reference bundle's derived block is incomplete — re-deriving.")
        return False

    ctx["scoring_ctx"] = scoring_ctx
    ctx["valid_centroids"] = valid_centroids
    ctx["global_mean"] = global_mean
    # Re-establish the alias pack_derived collapsed — one bank, two readers.
    ctx["seed_bg_bank"] = bg_bank
    # Recomputed rather than stored: it is one matvec over two tensors the block already
    # carries, so keeping it out of the payload leaves every existing v2 bundle valid —
    # no BUNDLE_VERSION bump, no new DERIVED_PARAM_KEYS entry, no fleet-wide re-derive.
    ctx["seed_global_bg"] = compute_global_bg(global_mean, bg_bank)
    return True


# ──────── compatibility ────────

def _check_mergeable(bundles: list[Bundle]) -> None:
    """Reject merges across incompatible encoders or feature geometries."""
    fps = [b.fingerprint for b in bundles]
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

    Only the load-breaking dims are checked: ``image_size`` shapes the masks and the
    positional basis, ``svd_comps`` shapes the debiasing basis. ``load_bundle``
    guarantees a fingerprint is present, so this check is unconditional.
    """
    fp = bundle.fingerprint
    mismatches = []
    if int(fp.get("image_size", -1)) != int(model.image_size):
        mismatches.append(f"image_size {fp.get('image_size')} != model {model.image_size}")
    if int(fp.get("svd_comps", -1)) != int(model.svd_components):
        mismatches.append(f"svd_comps {fp.get('svd_comps')} != model {model.svd_components}")
    if mismatches:
        raise ValueError("reference bundle incompatible with model: " + "; ".join(mismatches))


# ──────── merge ────────

def merge_bundles(in_paths: list, out_path) -> dict:
    """Merge reference bundles by concatenating per-patch features and recomputing the prototype.

    The merged bundle carries **no derived block**. Every input's clustering was run
    over its own support set, so none of them describes the concatenation — reusing
    one would score the merged references against another bundle's anchors. Merge
    deliberately stays encoder-free and GPU-free, so it does not re-derive either;
    the first target run to consume the merged bundle re-derives once, exactly as it
    did before this block existed.
    """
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

    fingerprint = bundles[0].fingerprint  # _check_mergeable proved these all agree
    provenance = [entry for b in bundles for entry in (b.provenance or [])]
    if any("derived" in b.ctx for b in bundles):
        logger.info(
            "Dropping the inputs' derived reference context — it describes each bundle's "
            "own support set, not the merge. The first target run will re-derive it.")
    save_bundle(out_path, ctx, fingerprint, provenance)
    return ctx


# ──────── export (encode refs → bundle) ────────

def fingerprint_from_args(args) -> dict:
    """Encode fingerprint for the params that change the encoder features."""
    return {
        "model_size": args.model_size,
        "image_size": int(args.image_size),
        "amp_encoder": bool(getattr(args, "amp_encoder", False)),
        "svd_comps": int(args.svd_comps),
    }


def build_bundle_from_refs(ref_pairs: list, args, out_path) -> dict:
    """Encode (image, mask) reference pairs once and save a portable bundle.

    Two groups of parameters shape the result. The encode fingerprint (model_size /
    image_size / svd_comps / amp_encoder) determines the features themselves and must
    match at consume time. ``DERIVED_PARAM_KEYS`` determine the derived context this
    also computes and stores — the reference clustering, which is target-independent
    and so is paid here, once, instead of on every target run. Those four are
    recorded alongside it so a target run configured differently can tell it must
    re-derive; see :func:`restore_derived`.
    """
    from .models import build_insid3

    derive_params = derived_params_from_args(args)
    model = build_insid3(
        model_size=args.model_size,
        image_size=int(args.image_size),
        svd_components=int(args.svd_comps),
        amp_encoder=bool(getattr(args, "amp_encoder", False)),
        device=args.device,
        normalization=getattr(args, "normalization", "sat"),
        **derive_params,
    )
    model.to(args.device).eval()
    model.reset_state()
    for img_path, mask_path in ref_pairs:
        model.set_reference(img_path, mask_path)
    # The full reference side: encode, then the clustering that used to be redone by
    # every consumer. Deliberately the two calls rather than build_reference_context,
    # so reset_state can drop the reference IMAGES (S x 3 x image_size^2) before the
    # derive allocates the background bank — the encode's peak and the derive's peak
    # no longer have to fit on the device at once.
    ctx = model.encode_reference_core()
    model.reset_state()
    ctx = model.derive_reference_context(ctx)
    pack_derived(ctx, derive_params)

    provenance = [
        {"source": f"{img}|{mask}", "n_refs": 1, "ref_key": None}
        for img, mask in ref_pairs
    ]
    save_bundle(out_path, ctx, fingerprint_from_args(args), provenance)
    return ctx


# ──────── CLI ────────

def _export_namespace(a: argparse.Namespace) -> argparse.Namespace:
    """The subset of args ``build_bundle_from_refs`` reads: the encode-fingerprint
    parameters plus the knobs that shape the derived reference clustering it stores."""
    return argparse.Namespace(
        model_size=a.model_size,
        image_size=a.image_size,
        svd_comps=a.svd_comps,
        amp_encoder=a.amp_encoder,
        device=a.device,
        cluster_distance_threshold=a.cluster_distance_threshold,
        purify_distance_threshold=a.purify_distance_threshold,
        purify_min_population=a.purify_min_population,
        amp_clustering=a.amp_clustering,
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
    derived = c.get("derived")
    if not derived:
        print("derived:     none — a consumer will re-derive the reference clustering")
    else:
        print(f"derived params: {derived.get('params')}")
        for k in ("centroids", "valid_centroids", "bg_bank", "shield_per_bg",
                  "ref_mean", "global_mean"):
            t = derived.get(k)
            print(f"  {k}: {tuple(t.shape) if t is not None else '-'}")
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
    p_export.add_argument("--amp-encoder", dest="amp_encoder", action="store_true",
                          help="bf16 autocast for the encoder forward (default fp32).")
    p_export.add_argument("--device", default="cuda")
    # Shape the derived reference clustering stored in the bundle. Defaults match
    # build_insid3's, so an export that names none of them produces a block a
    # default-configured target run reuses.
    p_export.add_argument("--cluster-distance-threshold", type=float, default=0.35)
    p_export.add_argument("--purify-distance-threshold", type=float, default=0.35)
    p_export.add_argument("--purify-min-population", type=float, default=0.05)
    p_export.add_argument("--no-amp-clustering", dest="amp_clustering",
                          action="store_false", default=True,
                          help="Cluster in fp32 instead of bf16 (see utils/clustering.py).")

    p_info = sub.add_parser("info", help="Print a bundle's header, shapes, and provenance.")
    p_info.add_argument("bundle", help="Bundle path.")

    args = parser.parse_args(argv)

    if args.command == "merge":
        merge_bundles(args.inputs, args.out)
    elif args.command == "export":
        build_bundle_from_refs([tuple(r) for r in args.ref], _export_namespace(args), args.out)
    elif args.command == "info":
        _print_info(args.bundle)


if __name__ == "__main__":
    main()
