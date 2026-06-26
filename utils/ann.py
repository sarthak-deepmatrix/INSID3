"""FAISS GPU approximate nearest-neighbour helpers for the backward patch vote.

The backward matching pass needs, for every target patch, the index of its single
most-similar reference patch. Features are L2-normalized + positionally-debiased,
so inner product == cosine similarity and ``METRIC_INNER_PRODUCT`` reproduces the
exact ``argmax`` search (modulo IVF's approximation).

Importing ``faiss.contrib.torch_utils`` lets FAISS ``train``/``add``/``search``
accept torch CUDA tensors directly, so no host transfer is needed.
"""

from __future__ import annotations

import math

import torch

import faiss
from faiss.contrib import torch_utils  # noqa: F401  (enables torch-tensor I/O)


_RES = None  # Lazily created, shared StandardGpuResources (allocation is expensive).


def _resources():
    global _RES
    if _RES is None:
        _RES = faiss.StandardGpuResources()
    return _RES


def build_ivf_index(ref_feats: torch.Tensor):
    """Build a GPU IVF-Flat (inner-product) index over reference patch features.

    Args:
        ref_feats: (N, C) contiguous float32 CUDA tensor of L2-normalized features.
            Used both as the IVF training set and the database (the bank is small).

    Returns:
        A trained, populated ``faiss.GpuIndexIVFFlat`` with ``nprobe`` set.
    """
    ref_feats = ref_feats.contiguous().float()
    n, c = ref_feats.shape
    res = _resources()

    # nlist sized for the small per-reference bank; nprobe trades recall for speed.
    nlist = max(1, min(n, int(round(math.sqrt(n)))))
    nprobe = min(nlist, max(1, nlist // 4))

    quantizer = faiss.GpuIndexFlatIP(res, c)
    index = faiss.GpuIndexIVFFlat(res, c, nlist, faiss.METRIC_INNER_PRODUCT)
    index.quantizer = quantizer  # keep a reference alive
    index.train(ref_feats)
    index.add(ref_feats)
    index.nprobe = nprobe
    return index


def ivf_nearest(index, tgt_feats: torch.Tensor) -> torch.Tensor:
    """Return the nearest reference-patch index for each target patch.

    Args:
        index: a populated index from :func:`build_ivf_index`.
        tgt_feats: (M, C) contiguous float32 CUDA tensor of L2-normalized features.

    Returns:
        (M,) long tensor of database indices. IVF misses (-1) are left as -1 for
        the caller to treat as "no vote".
    """
    tgt_feats = tgt_feats.contiguous().float()
    _, idx = index.search(tgt_feats, 1)  # (M, 1)
    return idx[:, 0].long()


def ivf_topk_mean(index, queries: torch.Tensor, k: int) -> torch.Tensor:
    """Mean inner-product similarity to the top-k nearest database vectors.

    FAISS analogue of ``(queries @ bank.T).topk(k).values.mean(dim=1)`` used by the
    contrastive background term. For ``METRIC_INNER_PRODUCT`` the returned distances
    are the similarities themselves (larger = closer). IVF misses (id ``-1``) are
    dropped from each row's mean.

    Args:
        index: a populated inner-product index from :func:`build_ivf_index`.
        queries: (M, C) contiguous float32 CUDA tensor of L2-normalized features.
        k: number of neighbours to average.

    Returns:
        (M,) tensor of per-query mean top-k similarity.
    """
    queries = queries.contiguous().float()
    sims, idx = index.search(queries, k)  # (M, k) similarities + ids
    valid = idx >= 0
    sims = torch.where(valid, sims, torch.zeros_like(sims))
    counts = valid.sum(dim=1).clamp(min=1)
    return sims.sum(dim=1) / counts
