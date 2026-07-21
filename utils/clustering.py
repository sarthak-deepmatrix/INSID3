"""Clustering utilities."""

import atexit
import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import fcluster, linkage

from .._linkage_worker import linkage_from_condensed
from .data import downsample_mask

logger = logging.getLogger("insid3.clustering")


def cosine_distance_cpu(X: torch.Tensor) -> "tuple[np.ndarray | None, int]":
    """GPU cosine-distance → host *condensed* upper triangle (device-touching half).

    Computes the (N, N) cosine-distance matrix on-device but transfers only its condensed
    upper triangle (length N*(N-1)/2) to the host — exactly scipy's condensed-distance
    layout, so it feeds ``linkage`` directly with no host-side ``squareform``. This halves
    the D2H copy (N²→N²/2 floats) and removes the single-threaded ``squareform`` that
    otherwise pinned the main thread, at zero cost to the partition (identical input bytes,
    identical clustering). The gather is in row-major (i<j) order, matching scipy.
    This is the only part of agglomerative clustering that touches CUDA, so it must run on
    the thread that owns the stream; the returned array feeds the pure-CPU ``linkage``.

    Returns:
        (cond, n) where ``cond`` is the 1-D condensed distance array on the host (or
        ``None`` when ``N <= 1``, i.e. nothing to cluster) and ``n`` is the patch count.
    """
    n = X.shape[0]
    if n <= 1:
        return None, n
    S = (X @ X.T).clamp(-1, 1)
    iu = torch.triu_indices(n, n, offset=1, device=S.device)  # row-major upper triangle
    cond = (1.0 - S)[iu[0], iu[1]]                             # condensed, scipy-ordered
    return cond.cpu().numpy(), n


def linkage_labels(cond: "np.ndarray | None", n: int, distance_threshold: float) -> np.ndarray:
    """Average-linkage partition from a host *condensed* distance array (pure CPU, GIL-released).

    ``linkage``/``fcluster`` are C routines that release the GIL, so calling this from a
    ``ThreadPoolExecutor`` runs many tiles' linkages concurrently on separate cores — the
    win that hides the per-tile clustering stall behind the GPU. ``cond`` already arrives
    condensed from :func:`cosine_distance_cpu` (built on-device), so there is no host-side
    ``squareform``. Returns 0-based contiguous labels (callers use ``labels.max()+1`` as K).

    ``distance_threshold`` is a **cosine distance** in [0, 2] — clusters merge while they
    are closer than this. It is used as-is; nothing in this module inverts it.
    """
    if cond is None:
        return np.zeros(n, dtype=np.int64)
    Z = linkage(cond, method='average')                                     # nn-chain, O(N^2)
    return fcluster(Z, t=float(distance_threshold), criterion='distance') - 1  # 1..K -> 0..K-1


# ── Clustering process pool ───────────────────────────────────────────────────
# scipy's `linkage` holds the GIL, so threads don't parallelize it (measured ~1.0x);
# only separate processes give real multi-core speedup (measured ~2x at batch 8, more
# in steady state). The pool is a persistent, lazily-built singleton (spawn context, so
# CUDA in the parent is untouched) reused across every batch — spawn startup is paid once.

_LINKAGE_POOL = None
_LINKAGE_POOL_WORKERS = 0
_LINKAGE_POOL_DISABLED = False  # set once if the pool can't be built (e.g. daemonic parent)


def _get_linkage_pool(workers: int):
    """Return the shared ProcessPoolExecutor, or None to signal a serial fallback.

    None is returned when workers<=1, when we're inside a daemonic process (its workers are
    not allowed to spawn children), or if pool construction fails for an environmental
    reason. In all those cases the caller clusters serially — same labels, just slower.

    Note the failure mode this guards: losing the pool is a *performance* regression, not a
    correctness one, so it must not abort inference. But it also must not pass silently,
    hence the warnings — a run quietly clustering serially looks like a mysterious slowdown.
    """
    global _LINKAGE_POOL, _LINKAGE_POOL_WORKERS, _LINKAGE_POOL_DISABLED
    if workers <= 1 or _LINKAGE_POOL_DISABLED:
        return None
    if multiprocessing.current_process().daemon:
        # Daemonic process: not allowed to have children, so cluster serially here and
        # rely on whatever parallelism the enclosing pool already provides. Warned once.
        _LINKAGE_POOL_DISABLED = True
        logger.warning("Clustering pool unavailable inside a daemonic process; clustering "
                       "serially (slower, identical results).")
        return None
    if _LINKAGE_POOL is not None and _LINKAGE_POOL_WORKERS == workers:
        return _LINKAGE_POOL
    try:
        ctx = multiprocessing.get_context("spawn")  # don't fork a CUDA-initialized parent
        if _LINKAGE_POOL is not None:
            _LINKAGE_POOL.shutdown(wait=False)
        _LINKAGE_POOL = ProcessPoolExecutor(max_workers=workers, mp_context=ctx)
        _LINKAGE_POOL_WORKERS = workers
        atexit.register(_shutdown_linkage_pool)
        return _LINKAGE_POOL
    except (OSError, ValueError, ImportError, RuntimeError) as e:
        # Environmental failures only (no fds/PIDs, unsupported start method, a child that
        # can't import the worker). A broader `except Exception` here would swallow real
        # bugs in this function and report them as "no pool", so they stay uncaught.
        _LINKAGE_POOL_DISABLED = True
        logger.warning(
            "Could not start the %d-worker clustering pool (%s: %s); clustering serially "
            "for the rest of this process. Results are unchanged; throughput is not.",
            workers, type(e).__name__, e)
        return None


def _shutdown_linkage_pool():
    global _LINKAGE_POOL
    if _LINKAGE_POOL is not None:
        _LINKAGE_POOL.shutdown(wait=False)
        _LINKAGE_POOL = None


class LinkageHandle:
    """Deferred result of a clustering submission (Tier 2 producer/consumer).

    ``submit_linkage`` returns this immediately after dispatching the linkages to the pool,
    so the caller can do other work (e.g. encode the next chunk on the GPU) before blocking
    on :meth:`result`. When the pool is unavailable the labels are computed eagerly and
    :meth:`result` just returns them, so callers need no special-casing.
    """

    def __init__(self, out: list, pending: list):
        self._out = out                # label arrays, with None placeholders for `pending`
        self._pending = pending        # list of (index, Future)

    def result(self) -> list:
        """Block until every linkage finishes; return labels aligned with the input."""
        for i, fut in self._pending:
            self._out[i] = fut.result()
        return self._out


def submit_linkage(dists: list, distance_threshold: float, workers: int) -> LinkageHandle:
    """Dispatch per-tile linkage to the pool and return a :class:`LinkageHandle` at once.

    Each ``dists`` entry is already condensed on-device by :func:`cosine_distance_cpu`, so
    the pickled payload is the half-size condensed array and no host ``squareform`` runs on
    the main thread. n<=1 tiles are filled inline. With no pool (workers<=1 / daemonic /
    unavailable) the work runs eagerly and the handle resolves immediately — same result.
    """
    pool = _get_linkage_pool(workers)
    out: list = [None] * len(dists)
    if pool is None:
        for i, (cond, n) in enumerate(dists):
            out[i] = linkage_labels(cond, n, distance_threshold)
        return LinkageHandle(out, [])
    pending = []
    for i, (cond, n) in enumerate(dists):
        if cond is None:
            out[i] = np.zeros(n, dtype=np.int64)
        else:
            pending.append((i, pool.submit(linkage_from_condensed, (cond, distance_threshold))))
    return LinkageHandle(out, pending)


def agglomerative_clustering(X: torch.Tensor, distance_threshold: float) -> torch.Tensor:
    """Partition patches into clusters using cosine-distance agglomerative clustering.

    Average-linkage on cosine distance — the same partition the sklearn
    ``AgglomerativeClustering(metric='precomputed', linkage='average')`` produced, but via
    scipy's O(N^2) nn-chain ``linkage`` (~2x faster, and scipy is already a dependency).
    The cosine matrix is computed on-device; only the inherently sequential linkage step
    runs on CPU. Returns 0-based contiguous labels (callers use ``labels.max()+1`` as K
    and index directly by label).

    This is the single-tile composition of :func:`cosine_distance_cpu` +
    :func:`linkage_labels`; the batched path calls those two halves directly so the CPU
    half can be parallelized across a chunk's tiles.

    Args:
        X: (N, C) L2-normalized patch features.
        distance_threshold: cosine-distance cutoff; patches merge while closer than this.
            Used as-is — every ``*_distance_threshold`` in this codebase means the same
            thing and none of them are inverted on the way in.

    Returns:
        (N,) integer cluster labels.
    """
    D, n = cosine_distance_cpu(X)
    labels = linkage_labels(D, n, distance_threshold)
    return torch.from_numpy(labels).long().to(X.device)


def compute_cluster_prototypes(X: torch.Tensor, labels: torch.Tensor, K: int) -> torch.Tensor:
    """Compute an L2-normalized prototype for each cluster.

    Args:
        X: (N, C) patch features.
        labels: (N,) integer cluster assignments.
        K: number of clusters.

    Returns:
        (K, C) L2-normalized prototypes.
    """
    protos = []
    for k in range(K):
        idx = (labels == k)
        mu = X[idx].mean(dim=0) if idx.any() else torch.randn_like(X[0])
        protos.append(F.normalize(mu, p=2, dim=0).unsqueeze(0))
    return torch.cat(protos, dim=0)


def compute_ref_prototype(feat_refs_deb: torch.Tensor, ref_masks: torch.Tensor) -> torch.Tensor:
    """Aggregate masked foreground patches into a single reference prototype.

    Per reference, average the debiased features under its (downsampled) foreground
    mask; average those per-reference means across references with equal weight, then
    L2-normalize. References whose mask is empty (negative examples) contribute nothing.

    This is the single source of truth for the reference prototype: ``predict_mask``,
    ``_build_reference_context``, and the merge of portable reference bundles all call
    it, so a merged bundle's prototype is bit-identical to a single combined run.

    Args:
        feat_refs_deb: (S, C, h, w) L2-normalized, positionally-debiased ref features.
        ref_masks: (S, 1, H, W) binary masks at image resolution.

    Returns:
        (C, 1) L2-normalized prototype.
    """
    S = feat_refs_deb.shape[0]
    _, _, h, w = feat_refs_deb.shape
    ref_prototypes = []
    for s in range(S):
        mask_s = downsample_mask(ref_masks[s:s + 1], h, w)
        fg = feat_refs_deb[s][:, mask_s]
        if fg.shape[1] > 0:
            ref_prototypes.append(fg.mean(dim=1))
    return F.normalize(
        torch.stack(ref_prototypes).mean(dim=0), p=2, dim=0
    ).unsqueeze(1)


def compute_purified_reference(
    feat_refs_deb: torch.Tensor,
    ref_masks: torch.Tensor,
    purify_min_population: float,
    purify_distance_threshold: float,
) -> dict:
    """Phase 1: Semantic Mask Purification & multi-anchor centroid extraction.

    Amputates CRF/annotation noise from the raw reference mask *without* spatial
    erosion, using internal feature density. Features inside the raw noisy mask R
    are agglomerative-clustered; clusters whose population weight
    ``w_n = |C_n| / |R|`` falls below ``purify_min_population`` are discarded as noise. The
    survivors define three anchors used by the spatial-trap candidate rule and
    the star/multi_anchor seed selection:

      - ``valid_centroids`` (mu_c): one L2-normalized mean feature vector per
        surviving cluster — a multi-modal anchor set (e.g. sunlit vs. shadowed
        roof) that replaces the single collapsed prototype (fixes Prototype
        Collapse).
      - ``global_mean`` (mu_global): the L2-normalized mean of every patch in the
        purified region — the single aggregate shield that suppresses Trojan
        background distractors (a road can no longer hide behind one noise mode).
      - ``purified_in_ref``: a boolean over every reference patch (row-major,
        aligned with ``ref_flat``), True where the patch belongs to a surviving
        cluster — the purified mask as a spatial union.
      - ``ref_flat``: (N_ref, C) L2-normalized features of every reference patch,
        for the spatial-trap nearest-neighbor search over the whole image Omega.

    Args:
        feat_refs_deb: (S, C, h, w) L2-normalized, positionally-debiased ref features.
        ref_masks: (S, 1, H, W) binary masks at image resolution.
        purify_min_population: minimum cluster population weight to survive (e.g. 0.05).
        purify_distance_threshold: cosine-distance cutoff for the in-mask
            agglomerative clustering. A cosine distance, used as-is.

    Returns:
        dict with ``valid_centroids`` (M, C), ``global_mean`` (C,),
        ``purified_in_ref`` (N_ref,) bool, ``ref_flat`` (N_ref, C).
    """
    S, C, h, w = feat_refs_deb.shape
    device = feat_refs_deb.device
    n_ref = S * h * w

    # Every reference patch, row-major (s, row, col) -> flat index; L2-normalized so
    # the spatial-trap cosine NN over Omega is a plain dot product.
    ref_flat = F.normalize(
        feat_refs_deb.permute(0, 2, 3, 1).reshape(n_ref, C), p=2, dim=1
    )
    purified_in_ref = torch.zeros(n_ref, dtype=torch.bool, device=device)

    # Foreground boolean aligned with ref_flat (mirrors compute_ref_prototype).
    mask_flat = torch.zeros(n_ref, dtype=torch.bool, device=device)
    for s in range(S):
        mask_s = downsample_mask(ref_masks[s:s + 1], h, w).reshape(-1)  # (h*w,)
        mask_flat[s * h * w:(s + 1) * h * w] = mask_s

    fg_idx = torch.nonzero(mask_flat, as_tuple=False).squeeze(1)  # indices into ref_flat
    R = ref_flat[fg_idx]  # (|R|, C) the raw, noisy mask features
    n_r = R.shape[0]
    if n_r == 0:  # no foreground annotated (all-negative references): empty anchors
        return {"valid_centroids": torch.zeros((0, C), device=device),
                "global_mean": torch.zeros(C, device=device),
                "purified_in_ref": purified_in_ref, "ref_flat": ref_flat}

    if n_r == 1:
        labels = torch.zeros(1, dtype=torch.long, device=device)
    else:
        labels = agglomerative_clustering(R, purify_distance_threshold)
    K = int(labels.max().item()) + 1

    # Population weight per cluster; keep clusters with w_n >= purify_min_population.
    counts = torch.bincount(labels, minlength=K).float()
    valid = (counts / float(n_r)) >= purify_min_population
    if not bool(valid.any()):
        # Never return empty anchors — fall back to the single largest cluster.
        valid = torch.zeros(K, dtype=torch.bool, device=device)
        valid[int(torch.argmax(counts).item())] = True

    centroids = []
    purified_local = torch.zeros(n_r, dtype=torch.bool, device=device)
    for k in range(K):
        if not bool(valid[k]):
            continue
        member = labels == k
        purified_local |= member
        centroids.append(F.normalize(R[member].mean(dim=0), p=2, dim=0).unsqueeze(0))
    valid_centroids = torch.cat(centroids, dim=0)  # (M, C)

    purified_in_ref[fg_idx[purified_local]] = True
    global_mean = F.normalize(R[purified_local].mean(dim=0), p=2, dim=0)  # (C,)

    return {"valid_centroids": valid_centroids, "global_mean": global_mean,
            "purified_in_ref": purified_in_ref, "ref_flat": ref_flat}
