"""Dependency-light worker for the clustering process pool.

Kept at the package top level, outside ``utils``, so a spawned pool child imports
``INSID3._linkage_worker`` and re-imports ONLY numpy + scipy — no torch, no encoder
stack — keeping per-worker spawn cheap. Average-linkage on cosine distance is pure CPU;
this is the function the pool fans out across cores.
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage


def linkage_from_condensed(args) -> np.ndarray:
    """(condensed_distance, distance_threshold) -> 0-based average-linkage labels.

    ``cond`` is the condensed upper triangle (scipy ``squareform``); condensing happens in
    the parent so the pickled payload is ~half a full square matrix. scipy upcasts to
    double internally, so the partition is identical to the serial path.

    ``distance_threshold`` is a cosine distance, used as-is — this must stay in lockstep
    with ``utils.clustering.linkage_labels``, which is the serial path for the same work.
    """
    cond, distance_threshold = args
    Z = linkage(cond, method='average')                                       # nn-chain, O(N^2)
    return fcluster(Z, t=float(distance_threshold), criterion='distance') - 1  # 1..K -> 0..K-1
