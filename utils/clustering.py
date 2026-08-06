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


# ── Clustering compute dtype ──────────────────────────────────────────────────
# The clustering matmuls (the cosine matrix and the anchor/prototype gathers) run in
# bf16 on CUDA. Precision is contained deliberately:
#   - only the *matmul/gather* is bf16; every reduction accumulates in fp32 via
#     ``mean(dtype=torch.float32)``, and nothing leaves this module in bf16.
#   - the condensed distances are upcast to fp32 before the host transfer; scipy's
#     ``linkage`` widens to fp64 regardless, so the CPU half is untouched.
#   - ``compute_ref_prototype`` is excluded (it is serialized into reference bundles).
#
# MEASURED on an L40S (synthetic 384-d features), so calibrate expectations:
#   - peak CUDA memory: ~11% lower (n=8000: 999 -> 882 MiB). NOT the ~50% the halved
#     matrix suggests, because peak was then dominated by ``torch.triu_indices``' int64
#     pair list (8*N^2 bytes — four times the bf16 similarity matrix it indexed), which
#     bf16 does not touch. That index is now a bool mask (1*N^2), so these MEASURED
#     numbers predate the change and the bf16 share of peak is correspondingly larger.
#   - speed: no measurable change (78.0 -> 77.1 ms/call at n=8000). The step is bound by
#     the index build, the gather and the D2H copy, not by the C=384-deep matmul.
#   - partition stability: bf16 carries 8 mantissa bits, so a cosine distance resolves to
#     ~0.004; pairs closer than that can reorder and move a merge across
#     ``distance_threshold``. In practice that only bites in one regime. With clusters
#     separated relative to the threshold (nearest-pair distance well under it — the
#     regime the tuned thresholds assume) bf16 and fp32 produced ARI = 1.0, usually
#     label-identical, and purification anchors agreeing to cos = 1 - 6e-8. Only when
#     the data is near-tied AT the threshold (p1 distance 0.44 against a 0.5 cut, where
#     the partition shatters into ~110 fragments) did they diverge, ARI ~= 0.89 — and
#     there bf16 was not the worse of the two against ground truth (0.798 vs 0.794); the
#     partition is simply unstable at that operating point regardless of dtype.
# Net: a modest memory saving, no speedup, and no measurable quality cost outside an
# already-degenerate regime. On by default; ``set_cluster_matmul_dtype(False)`` (config:
# ``amp_clustering``) restores fp32 exactly and reproducibly.
#
# Downstream scoring (utils/candidate.py, utils/seeds.py) stays fp32 by design; do not
# widen this policy to those.
_CLUSTER_MATMUL_DTYPE = torch.bfloat16


def set_cluster_matmul_dtype(use_bf16: bool) -> None:
    """Process-wide switch for the clustering compute dtype (see the notes above).

    Set from ``INSID3Model.__init__`` so it follows the model's ``amp_clustering``
    argument. It is module state rather than a threaded parameter because
    ``compute_cluster_prototypes`` is called from ``utils/seeds.py``, which holds no
    model reference. Nothing dtype-dependent crosses into the linkage process pool —
    the workers only see the fp32 condensed array — so the global is not shared state
    across processes.
    """
    global _CLUSTER_MATMUL_DTYPE
    _CLUSTER_MATMUL_DTYPE = torch.bfloat16 if use_bf16 else torch.float32


def _cluster_cast(X: torch.Tensor) -> torch.Tensor:
    """Cast to the clustering matmul dtype — bf16 on CUDA, unchanged everywhere else.

    CPU bf16 matmul is slower than fp32 on most hosts and the memory pressure this
    guards against is a GPU problem, so the CPU path deliberately keeps fp32.
    """
    if X.is_cuda and X.is_floating_point():
        return X.to(_CLUSTER_MATMUL_DTYPE)
    return X


def cosine_distance_cpu(X: torch.Tensor) -> "tuple[np.ndarray | None, int]":
    """GPU cosine-distance → host *condensed* upper triangle (device-touching half).

    Computes the (N, N) cosine-distance matrix on-device but transfers only its condensed
    upper triangle (length N*(N-1)/2) to the host — exactly scipy's condensed-distance
    layout, so it feeds ``linkage`` directly with no host-side ``squareform``. This halves
    the D2H copy (N²→N²/2 floats) and removes the single-threaded ``squareform`` that
    otherwise pinned the main thread. The gather is in row-major (i<j) order, matching
    scipy. This is the only part of agglomerative clustering that touches CUDA, so it must
    run on the thread that owns the stream; the returned array feeds the pure-CPU
    ``linkage``.

    The product runs in bf16 on CUDA (see ``_CLUSTER_MATMUL_DTYPE``); only the N²/2
    condensed half is widened back to fp32, so peak is bf16·N² + fp32·N²/2 instead of
    fp32·N² + fp32·N²/2.

    The upper triangle is selected with a **boolean mask, not** ``triu_indices``. That
    used to be the true peak here: an int64 pair list of 2·(N²/2)·8 = 8·N² bytes, four
    times the bf16 matrix it indexed (134 MB against 34 MB at N=4096), which is why the
    bf16 cast only took ~11% off peak instead of the ~33% it implies. A bool mask is
    1·N² bytes — 8× smaller — and ``masked_select`` returns elements in row-major order,
    which IS scipy's condensed (i<j) layout, so the ordering contract is unchanged. A
    per-row ``cat`` of ``S[i, i+1:]`` slices would drop the helper entirely, at the cost
    of an N-iteration Python loop per tile; the mask keeps it one vectorized op. The host
    bytes stay fp32.

    Returns:
        (cond, n) where ``cond`` is the 1-D condensed distance array on the host, always
        fp32 (or ``None`` when ``N <= 1``, i.e. nothing to cluster), and ``n`` is the
        patch count.
    """
    n = X.shape[0]
    if n <= 1:
        return None, n
    Xc = _cluster_cast(X)
    S = Xc @ Xc.T                                              # (N, N) bf16 on CUDA
    iu = torch.ones(n, n, dtype=torch.bool, device=S.device).triu_(1)  # row-major upper triangle
    # Widen *after* the gather so the fp32 copy is the half-size condensed vector, not the
    # full matrix. Clamping the distance to [0, 2] is equivalent to the old clamp of the
    # similarity to [-1, 1], and also absorbs the bf16 rounding around cos = ±1.
    cond = (1.0 - S[iu].float()).clamp_(0.0, 2.0)              # condensed, scipy-ordered
    del iu, S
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

    The per-cluster gather is bf16 on CUDA, but the mean **accumulates in fp32**
    (``dtype=torch.float32``) and the returned prototypes are fp32 — a bf16 accumulator
    over a few thousand patches would lose far more than the cast saves, and these
    prototypes are what the fp32 seed scoring matches against.

    Args:
        X: (N, C) patch features.
        labels: (N,) integer cluster assignments.
        K: number of clusters.

    Returns:
        (K, C) fp32 L2-normalized prototypes.
    """
    Xc = _cluster_cast(X)
    protos = []
    for k in range(K):
        idx = (labels == k)
        mu = (Xc[idx].mean(dim=0, dtype=torch.float32) if idx.any()
              else torch.randn(X.shape[1], device=X.device, dtype=torch.float32))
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

    Deliberately **fp32 throughout**, unlike the rest of this module: it is a pure
    reduction with no matmul to accelerate, and it is serialized into reference bundles,
    where that bit-identity is the invariant merging relies on.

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


# Host-memory budget for the level-1 condensed distance arrays held in flight in
# compute_purified_reference. Each is n_s*(n_s-1)/2 fp32 — 33.5 MiB at the n_s = 4096
# ceiling — and submit_linkage pickles it to a worker, so the batch is resident twice
# over. 512 MiB keeps a wide pool fed without letting a 100-reference set queue GiBs of
# condensed arrays at once. Purely a memory/throughput dial: it changes no result.
_PURIFY_LINKAGE_BUDGET_BYTES = 512 << 20


def compute_purified_reference(
    feat_refs_deb: torch.Tensor,
    ref_masks: torch.Tensor,
    purify_min_population: float,
    purify_distance_threshold: float,
    workers: int = 1,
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

    **The clustering is two-level, per reference then across references.** Pooling
    every reference's foreground into one agglomerative clustering made this the
    only unbounded step in the package: average-linkage is O(N^2) in time and
    memory over ``N = sum_s n_s``, so a dense (N, N) matrix (~5*N^2 bytes peak, see
    :func:`cosine_distance_cpu`) exhausted a 24 GB GPU around N ~= 70k and capped the
    usable reference set at roughly 5-10 tiles. Clustering is decomposable here, so:

      - **Level 1** clusters each reference's foreground on its own. Each reference is
        an ``h x w`` patch grid, so ``n_s <= h*w`` REGARDLESS of S — the same problem
        size as the per-tile target clustering, farmed to the same process pool via
        :func:`submit_linkage`. Cost drops from ``N^2`` to ``sum_s n_s^2`` (~``N^2/S``
        at equal sizes) and peak memory becomes independent of S.
      - **Level 2** clusters the level-1 cluster means against each other at the same
        threshold, so one semantic mode appearing in many references becomes one
        anchor with one pooled population.

    Two properties this ordering is load-bearing for:

      - **No population filter runs at level 1.** ``purify_min_population`` weighs a
        cluster against the GLOBAL foreground count, which is what lets purification
        discard an entire bad reference. Filtering per reference would give a mode
        split across S references a weight of ~1/S everywhere and purify away
        everything, falling through to the largest-cluster fallback.
      - **Per-reference sums are kept unnormalized alongside their counts**, so a
        merged cluster's mean is ``sum(sums)/sum(counts)`` — *exactly* the mean over
        the underlying patches. Only the PARTITION is approximate; the centroid
        arithmetic is exact.

    Where it differs from the old pooled clustering: two near-identical patches in
    different references can only meet at level 2, via their cluster means. Because
    the distance between two means is <= the mean pairwise distance that average-
    linkage would use, level 2 merges slightly more readily than pooling would —
    the approximation loses marginal modes rather than inventing them. Well-separated
    modes (the sunlit/shadowed roof case this design exists for) are unaffected, as
    their means are separated by more than the threshold. A single contributing
    reference skips level 2 entirely and reproduces the pre-change result exactly.

    Args:
        feat_refs_deb: (S, C, h, w) L2-normalized, positionally-debiased ref features.
        ref_masks: (S, 1, H, W) binary masks at image resolution.
        purify_min_population: minimum cluster population weight to survive (e.g. 0.05).
        purify_distance_threshold: cosine-distance cutoff for BOTH clustering levels.
            A cosine distance, used as-is.
        workers: process-pool width for the level-1 linkages (see
            :func:`submit_linkage`). ``<= 1`` runs them serially; results are identical.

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
    n_r = int(fg_idx.numel())
    if n_r == 0:  # no foreground annotated (all-negative references): empty anchors
        return {"valid_centroids": torch.zeros((0, C), device=device),
                "global_mean": torch.zeros(C, device=device),
                "purified_in_ref": purified_in_ref, "ref_flat": ref_flat}

    # ── Level 1: cluster each reference's foreground independently ────────────────
    # Condensed distances are built here (this is the only CUDA-touching half, so it
    # must run on the thread owning the stream) and the linkages are farmed to the
    # pool in byte-budgeted batches. Batching matters: submitting all S at once would
    # hold every condensed array in host memory AND pickle them all to workers
    # concurrently — up to S * 33.5 MiB at h*w = 4096.
    seg_sums: list[torch.Tensor] = []   # unnormalized fp32 sum per level-1 cluster
    seg_counts: list[int] = []          # member count per level-1 cluster
    seg_rows: list[torch.Tensor] = []   # member indices into ref_flat, for purified_in_ref
    n_refs_with_fg = 0

    pending_dists: list = []
    pending_rows: list[torch.Tensor] = []
    pending_bytes = 0

    def _drain() -> None:
        """Resolve the batched linkages and reduce each cluster to (sum, count, rows)."""
        nonlocal pending_dists, pending_rows, pending_bytes
        if not pending_dists:
            return
        for rows_s, labels_np in zip(
                pending_rows,
                submit_linkage(pending_dists, purify_distance_threshold, workers).result()):
            labels_s = torch.as_tensor(labels_np, device=device, dtype=torch.long)
            # bf16 gather, fp32 accumulation (see compute_cluster_prototypes). Summing
            # rather than averaging is what makes the level-2 recombination exact.
            Rc = _cluster_cast(ref_flat[rows_s])
            for k in range(int(labels_s.max().item()) + 1):
                member = labels_s == k
                cnt = int(member.sum().item())
                if cnt == 0:
                    continue
                seg_sums.append(Rc[member].sum(dim=0, dtype=torch.float32))
                seg_counts.append(cnt)
                seg_rows.append(rows_s[member])
            del Rc
        pending_dists, pending_rows, pending_bytes = [], [], 0

    for s in range(S):
        lo = s * h * w
        rows_s = torch.nonzero(mask_flat[lo:lo + h * w], as_tuple=False).squeeze(1) + lo
        if rows_s.numel() == 0:  # background rect / negative reference
            continue
        n_refs_with_fg += 1
        cond, n_s = cosine_distance_cpu(ref_flat[rows_s])
        pending_dists.append((cond, n_s))
        pending_rows.append(rows_s)
        pending_bytes += 0 if cond is None else cond.nbytes
        if pending_bytes >= _PURIFY_LINKAGE_BUDGET_BYTES:
            _drain()
    _drain()

    sums = torch.stack(seg_sums)                                            # (G, C) fp32
    counts = torch.tensor(seg_counts, device=device, dtype=torch.float32)   # (G,)
    G = sums.shape[0]

    # ── Level 2: merge equivalent modes across references ─────────────────────────
    if n_refs_with_fg <= 1:
        # The level-1 partition IS the pooled partition, so skip level 2 and reproduce
        # the pre-change result exactly. This is the common single-tile predict_mask case.
        group = torch.arange(G, device=device)
    elif G == 1:
        group = torch.zeros(1, dtype=torch.long, device=device)
    else:
        group = agglomerative_clustering(
            F.normalize(sums / counts.unsqueeze(1), p=2, dim=1), purify_distance_threshold)
    M = int(group.max().item()) + 1

    g_sums = torch.zeros(M, C, device=device, dtype=torch.float32).index_add_(0, group, sums)
    g_counts = torch.zeros(M, device=device, dtype=torch.float32).index_add_(0, group, counts)

    # Population weight per merged cluster, against the GLOBAL foreground count.
    valid = (g_counts / float(n_r)) >= purify_min_population
    if not bool(valid.any()):
        # Never return empty anchors — fall back to the single largest cluster.
        valid = torch.zeros(M, dtype=torch.bool, device=device)
        valid[int(torch.argmax(g_counts).item())] = True

    # sum/count is the exact pooled mean of the members; the anchors are matched
    # against in fp32 by the seed stage, so they stay fp32 on the way out.
    valid_centroids = F.normalize(
        g_sums[valid] / g_counts[valid].unsqueeze(1), p=2, dim=1)             # (M', C) fp32
    global_mean = F.normalize(
        g_sums[valid].sum(dim=0) / g_counts[valid].sum(), p=2, dim=0)         # (C,) fp32

    keep = valid[group]  # (G,) which level-1 clusters belong to a surviving merged cluster
    for j in torch.nonzero(keep, as_tuple=False).squeeze(1).tolist():
        purified_in_ref[seg_rows[j]] = True

    logger.debug(
        "Purification: %d fg patches over %d reference(s) -> %d level-1 clusters -> "
        "%d merged -> %d anchors.", n_r, n_refs_with_fg, G, M, int(valid.sum().item()))

    return {"valid_centroids": valid_centroids, "global_mean": global_mean,
            "purified_in_ref": purified_in_ref, "ref_flat": ref_flat}
