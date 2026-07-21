"""Dependency-light worker for the clustering process pool.

Kept at the package top level, outside ``utils``, so a spawned pool child imports
``INSID3._linkage_worker`` and re-imports ONLY numpy + scipy — no torch, no encoder
stack — keeping per-worker spawn cheap. Average-linkage on cosine distance is pure CPU;
this is the function the pool fans out across cores.
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage


def linkage_from_condensed(args) -> np.ndarray:
    """(condensed_distance, tau) -> 0-based contiguous average-linkage labels.

    ``cond`` is the condensed upper triangle (scipy ``squareform``); condensing happens in
    the parent so the pickled payload is ~half a full square matrix. scipy upcasts to
    double internally, so the partition is identical to the serial path.
    """
    cond, tau = args
    Z = linkage(cond, method='average')                                # nn-chain, O(N^2)
    return fcluster(Z, t=float(1.0 - tau), criterion='distance') - 1   # 1..K -> 0..K-1
