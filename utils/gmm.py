"""1-D Gaussian-mixture fitting and the two threshold rules built on it.

The pipeline makes two discrete decisions from a 1-D score distribution, and
they use the SAME fit but **different** rules — they are not interchangeable:

- :func:`analyze_scores` (docs/APPROACH.md §4) selects candidate *patches*.
  BIC over k in {2,3,4}, hard component assignment, highest-mean component wins,
  AND'd with a hard score floor. No Bayes crossing, no presence gate.
- :func:`gmm_bayes_threshold_calibrated` (§6.2) selects seed *clusters*.
  BIC over k in {2,3}, Bayes crossing between the top two components, a presence
  gate, and an additive calibration offset.

:func:`kmeans_1d_threshold_guarded` (§6.6) is the final per-cluster cutoff and
uses no GMM at all.

This module merges what were two separate copies of the EM fit (one under
``models/``, one under ``utils/``) that were both live on the same path. The
fits were byte-equivalent; only the decision rules above ever differed.
"""
from __future__ import annotations

import numpy as np

# ── EM convergence and initialization ──────────────────────────────────────
PI_MIN = 5e-3      # floor on any mixing weight (keeps a rare mode alive)
VAR_MIN = 1e-6     # floor on component variance
MAX_ITER = 100
TOL = 1e-6
Q_LO = 0.50        # init: background mean near the median of S
Q_HI = 0.97        # init: foreground mean near a high quantile of S


def fit_gmm_1d(s: np.ndarray, k: int) -> dict | None:
    """Fit a k-component 1-D GMM by EM.

    Returns mu/var/pi sorted ascending by mean (index 0 = background side), plus
    ``ll``, ``bic``, ``k``; or None when there are too few points. k>=3 lets a
    smeared or bimodal foreground (asphalt + shadow on one road) be captured by
    more than one high-mean component.

    Initialization is imbalance-aware: means are spread across quantiles
    [Q_LO..Q_HI] so EM does not start with every component buried in the
    majority mass.
    """
    s = np.asarray(s, dtype=np.float64).ravel()
    s = s[np.isfinite(s)]
    n = s.size
    if n < 4 * k:
        return None

    qs = np.linspace(Q_LO, Q_HI, k)
    mu = np.quantile(s, qs).astype(np.float64)
    mu += 1e-6 * np.arange(k)  # break ties
    var = np.full(k, max(s.var() / k, VAR_MIN))
    pi = np.full(k, 1.0 / k)

    prev_ll = -np.inf
    ll = -np.inf
    for _ in range(MAX_ITER):
        # E-step, via a numerically stable log-sum-exp.
        d = s[:, None] - mu[None, :]
        log_norm = -0.5 * (np.log(2 * np.pi * var)[None, :] + d * d / var[None, :])
        log_r = np.log(pi)[None, :] + log_norm
        m = log_r.max(axis=1, keepdims=True)
        r = np.exp(log_r - m)
        rsum = r.sum(axis=1, keepdims=True)
        r = r / rsum
        ll = (m.ravel() + np.log(rsum.ravel())).sum()

        # M-step.
        Nk = r.sum(axis=0)
        pi = np.clip(Nk / Nk.sum(), PI_MIN, 1 - PI_MIN)
        pi /= pi.sum()
        mu = (r * s[:, None]).sum(axis=0) / np.maximum(Nk, 1e-12)
        var = np.maximum((r * (s[:, None] - mu[None, :]) ** 2).sum(axis=0)
                         / np.maximum(Nk, 1e-12), VAR_MIN)

        if abs(ll - prev_ll) < TOL * max(1.0, abs(prev_ll)):
            break
        prev_ll = ll

    bic = -2 * ll + (3 * k - 1) * np.log(n)
    order = np.argsort(mu)
    return {"mu": mu[order], "var": var[order], "pi": pi[order],
            "ll": float(ll), "bic": float(bic), "k": k}


def fit_gmm_auto(s: np.ndarray, ks: tuple[int, ...]) -> dict | None:
    """Fit for each k in ``ks``, keep the lowest-BIC model.

    ``ks`` is explicit at every call site on purpose: the candidate rule uses
    (2,3,4) and the seed rule uses (2,3), and silently sharing a default is how
    the two copies of this code drifted apart.
    """
    best = None
    for k in ks:
        g = fit_gmm_1d(s, k=k)
        if g is not None and (best is None or g["bic"] < best["bic"]):
            best = g
    return best


def _responsibilities(s: np.ndarray, mu: np.ndarray, var: np.ndarray,
                      pi: np.ndarray) -> np.ndarray:
    """Posterior component responsibility per point — the E-step math that
    :func:`fit_gmm_1d` uses internally but does not return."""
    s = np.asarray(s, dtype=np.float64).ravel()
    d = s[:, None] - mu[None, :]
    log_norm = -0.5 * (np.log(2 * np.pi * var)[None, :] + d * d / var[None, :])
    log_r = np.log(pi)[None, :] + log_norm
    m = log_r.max(axis=1, keepdims=True)
    r = np.exp(log_r - m)
    return r / r.sum(axis=1, keepdims=True)


def _gauss_crossing(mu0, v0, p0, mu1, v1, p1) -> float:
    """Prior-weighted Gaussian crossing between two adjacent components — the
    root lying strictly between mu0 < mu1 (the Bayes boundary)."""
    a = 0.5 * (1.0 / v0 - 1.0 / v1)
    b = (mu1 / v1) - (mu0 / v0)
    C = np.log(p1 / p0) - 0.5 * np.log(v1 / v0)
    c = 0.5 * (mu0 * mu0 / v0 - mu1 * mu1 / v1) + C
    if abs(a) < 1e-12:
        return (-c / b) if abs(b) > 1e-12 else 0.5 * (mu0 + mu1)
    disc = b * b - 4 * a * c
    if disc <= 0:
        return 0.5 * (mu0 + mu1)
    roots = np.sort([(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)])
    between = [x for x in roots if mu0 < x < mu1]
    return float(between[0] if between else 0.5 * (mu0 + mu1))


def _median_filter_3x3(img: np.ndarray) -> np.ndarray:
    """3x3 median filter for a small 2-D score grid, pure NumPy, edge-replicated.

    O(9·H·W) with vectorized shifts — trivial for a 64x64 patch grid, and keeps
    this module free of an OpenCV / scikit-image dependency.
    """
    padded = np.pad(img, 1, mode="edge")
    H, W = img.shape
    stack = np.stack([padded[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)],
                     axis=0)
    return np.median(stack, axis=0)


def analyze_scores(s: np.ndarray, ks: tuple[int, ...] = (2, 3, 4),
                   min_score: float = 0.25,
                   spatial_shape: tuple[int, int] | None = None,
                   smooth: bool = True) -> dict | None:
    """Candidate-patch selection by GMM component assignment (§4).

    BIC-select k in ``ks``, hard-assign every patch to its most-responsible
    component, take the highest-mean component as foreground, then AND with a
    hard floor on the raw score::

        selected_j = [argmax_c r_jc == k-1] AND [s_j >= min_score]

    The floor matters because a GMM always splits *something*: on a near-empty
    tile the "foreground" component's mean can sit barely above background and
    the responsibility argmax will happily promote low-confidence patches. The
    floor is what makes an empty tile come out empty.

    With ``spatial_shape=(H, W)`` and ``smooth=True``, ``s`` is reshaped to its
    patch grid and 3x3-median-filtered *before* fitting. That averages away
    within-mode noise but pulls patches within one step of a real boundary
    toward whichever side is locally more common — the floor and the component
    assignment are what gate the final selection. The smoothed array is
    returned so callers need not recompute it.
    """
    s = np.asarray(s, dtype=np.float64).ravel()
    if spatial_shape is not None and smooth:
        H, W = spatial_shape
        if H * W != s.size:
            raise ValueError(
                f"spatial_shape {spatial_shape} (H*W={H * W}) doesn't match s.size={s.size}")
        s = _median_filter_3x3(s.reshape(H, W)).ravel()

    gmm = fit_gmm_auto(s, ks=ks)
    if gmm is None:
        return None
    mu, var, pi, k = gmm["mu"], gmm["var"], gmm["pi"], gmm["k"]
    resp = _responsibilities(s, mu, var, pi)
    hard_labels = resp.argmax(axis=1)
    fg_idx = k - 1  # mu sorted ascending -> highest mean is last
    return {
        "smoothed_scores": s,
        "gmm": gmm, "mu": mu, "var": var, "pi": pi, "k": k,
        "hard_labels": hard_labels, "fg_idx": fg_idx,
        "dominant_idx": int(np.argmax(pi)),
        "selected": (hard_labels == fg_idx) & (s >= min_score),
        "bayes_crossing": _gauss_crossing(mu[k - 2], var[k - 2], pi[k - 2],
                                          mu[k - 1], var[k - 1], pi[k - 1]),
        "min_score": min_score,
    }


# ── Torch backend: the same fit, batched and on-device ─────────────────────
#
# WHY: the numpy path above is reached once per target tile from
# ``locate_candidates``, and it is a HOST computation on GPU-resident scores. Every
# call is therefore a blocking D2H plus a few ms of CPU EM with the GPU idle — a
# bubble per tile, inside the very phase ``segment_stream`` is trying to run ahead
# with.
#
# WHY BATCHED: porting per-tile would not have helped. 100 EM iterations over 4096
# points is ~1000 kernel launches on arrays far too small to fill an SM, so a
# single-tile GPU fit is launch-latency-bound and roughly a wash with numpy. Fitting
# the whole chunk as (B, N) costs the SAME launches for B times the work, which is
# where the win actually comes from.
#
# NOT BIT-IDENTICAL TO THE NUMPY PATH. Two deliberate differences:
#   - EM runs a fixed MAX_ITER with no early break. Testing the TOL convergence
#     criterion per row would need a sync per iteration, defeating the point. Extra
#     iterations past convergence are near-no-ops (the parameters sit at a fixed
#     point), so the fits agree to well within TOL -- but "well within TOL" is not
#     "equal", and BIC selection between adjacent k is a discrete decision that a
#     tiny difference can flip.
#   - non-finite scores are down-weighted to zero rather than removed, so N (and
#     hence the BIC log-n term) counts them; the numpy path drops them first.
# Both are why ``gmm_backend`` exists: set it to "numpy" to get the old path back.

def _median_filter_3x3_t(img: "torch.Tensor") -> "torch.Tensor":
    """(B, H, W) -> (B, H, W). Mirror of :func:`_median_filter_3x3`.

    9 is odd, so torch's median (lower of the two middles on even counts) and
    numpy's (their mean) agree exactly here.
    """
    import torch
    import torch.nn.functional as F

    H, W = img.shape[-2:]
    padded = F.pad(img.unsqueeze(1), (1, 1, 1, 1), mode="replicate")[:, 0]
    stack = torch.stack([padded[:, dy:dy + H, dx:dx + W]
                         for dy in range(3) for dx in range(3)], dim=0)
    return stack.median(dim=0).values


def _fit_gmm_1d_t(s: "torch.Tensor", k: int, w: "torch.Tensor") -> dict:
    """Batched k-component EM. ``s``/``w`` are (B, N); returns (B, k) params + (B,) bic.

    ``w`` is a 0/1 weight that zeroes non-finite points out of every reduction --
    the shape-preserving stand-in for the numpy path's ``s[np.isfinite(s)]``.
    """
    import torch

    B, N = s.shape
    dt, dev = s.dtype, s.device
    n_eff = w.sum(dim=1).clamp_min(1.0)                                   # (B,)

    qs = torch.linspace(Q_LO, Q_HI, k, dtype=dt, device=dev)
    mu = torch.quantile(s, qs, dim=1).transpose(0, 1).contiguous()        # (B, k)
    mu = mu + 1e-6 * torch.arange(k, dtype=dt, device=dev)                # break ties
    # unbiased=False: numpy's var is ddof=0, torch's default is ddof=1.
    var = (s.var(dim=1, unbiased=False) / k).clamp_min(VAR_MIN)[:, None].repeat(1, k)
    pi = torch.full((B, k), 1.0 / k, dtype=dt, device=dev)

    two_pi = torch.tensor(2.0 * np.pi, dtype=dt, device=dev)
    ll = torch.zeros(B, dtype=dt, device=dev)
    for _ in range(MAX_ITER):
        # E-step (log-sum-exp stabilized), identical algebra to fit_gmm_1d.
        d = s[:, :, None] - mu[:, None, :]                                # (B, N, k)
        log_norm = -0.5 * (torch.log(two_pi * var)[:, None, :] + d * d / var[:, None, :])
        log_r = torch.log(pi)[:, None, :] + log_norm
        m = log_r.max(dim=2, keepdim=True).values
        r = torch.exp(log_r - m)
        rsum = r.sum(dim=2, keepdim=True)
        r = r / rsum
        ll = ((m.squeeze(2) + torch.log(rsum.squeeze(2))) * w).sum(dim=1)  # (B,)

        # M-step, with non-finite points carrying zero weight.
        rw = r * w[:, :, None]
        Nk = rw.sum(dim=1)                                                # (B, k)
        pi = (Nk / Nk.sum(dim=1, keepdim=True)).clamp(PI_MIN, 1 - PI_MIN)
        pi = pi / pi.sum(dim=1, keepdim=True)
        mu = (rw * s[:, :, None]).sum(dim=1) / Nk.clamp_min(1e-12)
        var = ((rw * (s[:, :, None] - mu[:, None, :]) ** 2).sum(dim=1)
               / Nk.clamp_min(1e-12)).clamp_min(VAR_MIN)

    bic = -2 * ll + (3 * k - 1) * torch.log(n_eff)
    order = mu.argsort(dim=1)                                             # ascending mean
    return {"mu": mu.gather(1, order), "var": var.gather(1, order),
            "pi": pi.gather(1, order), "bic": bic, "k": k}


def _responsibilities_t(s: "torch.Tensor", mu: "torch.Tensor", var: "torch.Tensor",
                        pi: "torch.Tensor") -> "torch.Tensor":
    """(B, N) + (B, k) params -> (B, N, k) posteriors. Mirror of _responsibilities."""
    import torch

    two_pi = torch.tensor(2.0 * np.pi, dtype=s.dtype, device=s.device)
    d = s[:, :, None] - mu[:, None, :]
    log_norm = -0.5 * (torch.log(two_pi * var)[:, None, :] + d * d / var[:, None, :])
    log_r = torch.log(pi)[:, None, :] + log_norm
    r = torch.exp(log_r - log_r.max(dim=2, keepdim=True).values)
    return r / r.sum(dim=2, keepdim=True)


def analyze_scores_torch(s: "torch.Tensor", ks: tuple[int, ...] = (2, 3, 4),
                         min_score: float = 0.25,
                         spatial_shape: tuple[int, int] | None = None,
                         smooth: bool = True) -> "torch.Tensor | None":
    """Batched on-device :func:`analyze_scores`. ``s`` is (B, N) -> (B, N) bool.

    Returns ONLY the selection mask, which is all ``locate_candidates`` consumes.
    The numpy version's diagnostic keys (mu/var/pi/bayes_crossing/hard_labels) are
    deliberately not computed: every one of them is either unused on this path or
    would force the host round-trip this exists to remove.

    Selecting the BIC-best k without a sync: compute the selection for each k, stack,
    and gather per row by ``argmin(bic)``. That is (len(ks), B, N) bools -- ~98 KB at
    the defaults -- and avoids the ragged-padding problem that picking the winning
    *fit* first would create, since each k has a different component count.

    Returns None when the batch is too small to fit, matching the numpy contract.
    """
    import torch

    if s.dim() == 1:
        s = s[None, :]
    B, N = s.shape
    if N < 4 * max(ks):
        return None

    s = s.to(torch.float64)
    if spatial_shape is not None and smooth:
        H, W = spatial_shape
        if H * W != N:
            raise ValueError(
                f"spatial_shape {spatial_shape} (H*W={H * W}) doesn't match s.shape[-1]={N}")
        s = _median_filter_3x3_t(s.reshape(B, H, W)).reshape(B, N)

    finite = torch.isfinite(s)
    # Replace non-finite with the row median so the quantile/variance init stays sane,
    # then carry `finite` as the weight so they contribute nothing to the fit itself.
    s = torch.where(finite, s, s.nan_to_num(0.0).median(dim=1, keepdim=True).values)
    w = finite.to(s.dtype)

    sels, bics = [], []
    for k in ks:
        fit = _fit_gmm_1d_t(s, k, w)
        resp = _responsibilities_t(s, fit["mu"], fit["var"], fit["pi"])
        # mu sorted ascending -> the highest-mean component is index k-1.
        sels.append((resp.argmax(dim=2) == (k - 1)) & (s >= min_score))
        bics.append(fit["bic"])

    best = torch.stack(bics, dim=1).argmin(dim=1)                         # (B,)
    return torch.stack(sels, dim=0)[best, torch.arange(B, device=s.device)]


# Presence gate + calibration for the seed threshold. The offset was determined
# by leave-one-out calibration against real annotator logs.
GMM_CAL_PRESENCE_PROM = 0.05
GMM_CAL_MIN_FG_FRAC = 0.001
GMM_CAL_OFFSET = -0.025


def gmm_bayes_threshold_calibrated(s: np.ndarray, ks: tuple[int, ...] = (2, 3),
                                   offset: float | None = None) -> tuple[float, dict]:
    """Seed-cluster threshold: Bayes crossing + presence gate + offset (§6.2).

    Returns ``(threshold, info)``; ``threshold = +inf`` means "no foreground".

    The gate is **presence-based, not separation-based**: the tile has
    foreground only if the highest-mean component is a prominent high-score
    mode. A faint or shaded target makes a shallow valley by design — semantic
    confusion compresses the score range — so a mode-separation test would
    wrongly erase it. The question asked is whether a real high-score mode
    exists at all, not whether it is well separated.

    For k=3 the components above the highest crossing are merged as foreground,
    so a smeared bimodal peak is not split.
    """
    if offset is None:
        offset = GMM_CAL_OFFSET
    s = np.asarray(s, dtype=np.float64).ravel()
    s = s[np.isfinite(s)]
    g = fit_gmm_auto(s, ks=ks)
    if g is None:
        return np.inf, {"reason": "too_few_points"}
    mu, var, pi, k = g["mu"], g["var"], g["pi"], g["k"]

    crossings = [_gauss_crossing(mu[i], var[i], pi[i], mu[i + 1], var[i + 1], pi[i + 1])
                 for i in range(k - 1)]
    bayes_crossing = float(crossings[-1])  # highest crossing = the FG/BG split

    top = k - 1
    dom = int(np.argmax(pi))
    prom = pi[top] / max(pi[dom], 1e-9)
    fg_frac = float(np.mean(s >= bayes_crossing)) if np.isfinite(bayes_crossing) else 0.0
    info = {"prom": float(prom), "fg_frac": fg_frac, "bayes_crossing": bayes_crossing,
            "mu": mu.tolist(), "var": var.tolist(), "pi": pi.tolist(), "k": int(k)}

    present = (mu[top] > mu[dom]) and (prom >= GMM_CAL_PRESENCE_PROM
                                       or fg_frac >= GMM_CAL_MIN_FG_FRAC)
    if not present or fg_frac < GMM_CAL_MIN_FG_FRAC:
        return np.inf, {"reason": "no_prominent_fg_mode", **info}
    return bayes_crossing + offset, {"reason": "ok", "offset": offset, **info}


def _kmeans_1d_two_means(x: np.ndarray,
                         max_iter: int = MAX_ITER) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 1-D 2-means (Lloyd's), numpy only.

    Restarts from a handful of deterministic seed pairs (extremes, quartiles,
    median) and keeps the lowest-inertia result — for 1-D data this matches
    ``sklearn.cluster.KMeans(n_clusters=2, n_init>=5)`` up to label order,
    without adding a scikit-learn dependency.

    Returns ``(labels, centers)`` with centers sorted ascending, so label 1 is
    always the higher-mean cluster.
    """
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    q25, q50, q75 = np.percentile(x, [25, 50, 75])

    best_labels, best_centers, best_inertia = None, None, np.inf
    for c0, c1 in [(lo, hi), (q25, q75), (q50, hi), (lo, q50)]:
        if c0 == c1:
            continue
        centers = np.array([c0, c1], dtype=np.float64)
        labels = np.zeros(x.shape[0], dtype=np.int64)
        for _ in range(max_iter):
            labels = (np.abs(x - centers[1]) < np.abs(x - centers[0])).astype(np.int64)
            new_centers = np.array([
                x[labels == 0].mean() if np.any(labels == 0) else centers[0],
                x[labels == 1].mean() if np.any(labels == 1) else centers[1],
            ])
            if np.allclose(new_centers, centers):
                centers = new_centers
                break
            centers = new_centers
        inertia = float(np.sum((x - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia, best_labels, best_centers = inertia, labels, centers

    if best_centers[0] > best_centers[1]:
        best_centers = best_centers[::-1]
        best_labels = 1 - best_labels
    return best_labels, best_centers


def kmeans_1d_threshold_guarded(scores: np.ndarray, min_r2: float,
                                absolute_bg_veto: float,
                                absolute_fg_pass: float) -> tuple[np.ndarray, dict]:
    """Final per-cluster cutoff on the combined score (``S_k`` in §6.6).

    Returns ``(keep_mask, info)``. Branches are checked in order; first match wins:

    1. ``max(scores) < absolute_bg_veto`` → ``bg_veto``: drop the entire tile.
    2. ``min(scores) > absolute_fg_pass`` → ``fg_pass``: keep every cluster.
    3. ``K < 3`` or ``r2 < min_r2`` → ``midpoint_fallback``: keep
       ``scores >= (absolute_bg_veto + absolute_fg_pass) / 2``.
    4. otherwise → ``kmeans_split``: keep the higher-mean cluster's members.

    ``r2 = 1 - SS_within / (SS_total + 1e-6)`` measures whether the 2-means
    split found genuine bimodality or merely bisected unimodal noise.

    Branch 1 is why this replaced an Otsu compare: Otsu *always* returns a
    threshold, so a noise-only tile got bisected into spurious foreground. This
    has a genuine "no foreground" exit.

    ``info`` carries ``reason`` (the branch that fired), ``r2`` and ``centers``
    (None unless a fit ran), and ``applied_thr`` — the scalar decision boundary,
    which is the midpoint between the two fitted centers for ``kmeans_split``
    (a 1-D 2-means assignment is exactly a threshold there), and None for
    ``bg_veto``/``fg_pass``, which keep everything or nothing regardless of
    where the mass sits.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    K = scores.shape[0]
    midpoint = (absolute_bg_veto + absolute_fg_pass) / 2.0

    def _info(reason, r2=None, centers=None, applied_thr=None):
        return {"reason": reason, "r2": r2, "centers": centers, "applied_thr": applied_thr}

    if np.max(scores) < absolute_bg_veto:
        return np.zeros(K, dtype=bool), _info("bg_veto")
    if np.min(scores) > absolute_fg_pass:
        return np.ones(K, dtype=bool), _info("fg_pass")
    if K < 3:
        return scores >= midpoint, _info("midpoint_fallback", applied_thr=midpoint)

    labels, centers = _kmeans_1d_two_means(scores)
    ss_total = np.sum((scores - scores.mean()) ** 2)
    ss_within = np.sum((scores - centers[labels]) ** 2)
    r2 = 1.0 - ss_within / (ss_total + 1e-6)

    if r2 < min_r2:
        return scores >= midpoint, _info("midpoint_fallback", r2=r2, centers=centers,
                                         applied_thr=midpoint)
    return labels == 1, _info("kmeans_split", r2=r2, centers=centers,
                              applied_thr=float(centers.mean()))
