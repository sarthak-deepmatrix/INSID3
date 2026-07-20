"""
insid3 adaptive thresholding for the 1D contrastive score
==========================================================
Score:  S = pos_sim - bg_sim   (per interaction, one value per candidate patch)

Goal: replace the HITL-tuned (gamma, beta) with an unsupervised, per-interaction
threshold on the bimodal distribution of S. Robust to EXTREME class imbalance
(foreground can be ~2% of patches) and to the empty-mask case (no foreground at
all -> return "nothing passes" instead of bisecting a single mode).

Designed for BOTH "Things" (buildings/cars: sharp modes, easy) and "Stuff"
(lakes/roads: amorphous, texture-heavy, thin, semantically confusable):

  - Lakes: water is distinct in DINOv3 -> deep clean valley, any method works.
  - Thin roads: <1-2% of patches -> tiny right-tail bump; naive Otsu lets the
    huge background peak drag the threshold right and swallow the road.
  - Faint/shaded roads: semantic confusion (road~rooftop) raises bg_sim, which
    compresses S and shifts the FG mode LEFT -> shallow valley. This is a REAL
    target with a shallow valley, so the "is there foreground?" test must key on
    PRESENCE of a high-S mode, not on mode SEPARATION (a separation gate would
    erase faint roads -- that was the bug in the first version).
  - Smeared roads: asphalt+shadow -> bimodal FG; a k=3 GMM captures/merges it.

Method hierarchy (see `segment_scores`):
  primary   : k in (2,3) GMM Bayes boundary + presence gate  ("gmm")
  thin tail : Triangle/Zack  ("triangle")  -- best cheap imbalance baseline
  smeared   : prominence-gated KDE valley from the right  ("kde")
  analytic  : Kittler-Illingworth  ("ki");   baseline-only: Otsu  ("otsu")
  default   : "auto" = GMM, and if GMM sees no FG, require UNANIMOUS triangle
              AND prominence-gated KDE consensus before overriding "empty".
              KDE can veto (+inf on no real valley); triangle -- being purely
              geometric -- can only refine location, never veto. This blocks
              the "triangle trap" where an empty bell curve's top few % get
              hallucinated as a faint road (faint-road rescue without FP).

On the note's "KDE-from-the-right is safest for roads": partly right, but bare
first-minimum-from-right is fragile -- KDE bandwidth is set by the 98% majority
and over-smooths the thin minority bump, while shrinking it invents tail-ripple
minima. Hence the KDE here is PROMINENCE-GATED, and it is a fallback voter, not
the sole method.

NOTE (untested on the author's machine): verify on your first real run (1) the
Bayes crossing in `_gauss_crossing` lands BETWEEN adjacent means, and (2) the
presence gate returns +inf for genuinely empty tiles while KEEPING faint roads.
The `__main__` block exercises lake/thin/faint/smeared/empty scenes for this.

Strategy pattern: `_THRESHOLD_STRATEGIES` maps a method name to a callable
returning (threshold, info); `segment_scores` dispatches through it (with "auto"
handled specially for its consensus-rescue logic). This mirrors the repo's
existing registry-based strategy dispatch in utils/vector_output.py.

No third-party deps beyond numpy. Torch entry point is optional.
"""
from __future__ import annotations
import numpy as np

# ---------------------------------------------------------------------------
# tunables (set once, globally -- NOT per interaction)
# ---------------------------------------------------------------------------
PI_MIN   = 5e-3     # floor on either mixing weight (keeps the rare mode alive)
VAR_MIN  = 1e-6     # floor on component variance
MAX_ITER = 100
TOL      = 1e-6
Q_LO     = 0.50     # init: background mean near the median of S
Q_HI     = 0.97     # init: foreground mean near a high quantile of S

# --- "Stuff" (roads/lakes) robustness knobs --------------------------------
# For amorphous classes the FG mode can be thin, smeared, or shifted LEFT toward
# the background by semantic confusion (road ~ rooftop). The presence test below
# therefore keys on a PROMINENT high-S mode, NOT on wide mode separation -- a
# shallow valley on a faint road is a real target, not an empty tile.
KDE_BW_SCALE   = 0.30   # bandwidth = KDE_BW_SCALE * robust-sigma(S); small on
                        # purpose so the thin minority mode is not over-smoothed
KDE_GRID       = 512
VALLEY_PROM    = 0.05   # min valley depth (fraction of the peak it sits below)
                        # for a KDE minimum to count as a real boundary
MIN_FG_FRAC    = 2e-3   # if the winning threshold selects fewer than this
                        # fraction of patches, treat as "no foreground"
PRESENCE_PROM  = 0.10   # a high-S mode must be this prominent (rel. to the main
                        # background peak) to count as foreground present


# ---------------------------------------------------------------------------
# 2-component 1D GMM via EM  (vectorised over all points; ~sub-ms for a tile)
# ---------------------------------------------------------------------------
def fit_gmm_1d(s: np.ndarray, k: int = 2):
    """Fit a k-component 1D GMM to score vector s by EM. Returns dict with
    mu (k,), var (k,), pi (k,), ll, bic -- components sorted ascending by mean
    (index 0 = lowest = background side). k>=3 lets a smeared/bimodal foreground
    (asphalt + shadow) be captured by more than one high-mean component."""
    s = np.asarray(s, dtype=np.float64).ravel()
    s = s[np.isfinite(s)]
    n = s.size
    if n < 4 * k:
        return None

    # imbalance-aware init: spread means across quantiles so EM does not start
    # with every component buried in the majority mass.
    qs = np.linspace(Q_LO, Q_HI, k)
    mu = np.quantile(s, qs).astype(np.float64)
    mu += 1e-6 * np.arange(k)                      # break ties
    var = np.full(k, max(s.var() / k, VAR_MIN))
    pi  = np.full(k, 1.0 / k)

    prev_ll = -np.inf
    for _ in range(MAX_ITER):
        d = s[:, None] - mu[None, :]
        log_norm = -0.5 * (np.log(2 * np.pi * var)[None, :] + d * d / var[None, :])
        log_r = np.log(pi)[None, :] + log_norm
        m = log_r.max(axis=1, keepdims=True)
        r = np.exp(log_r - m)
        rsum = r.sum(axis=1, keepdims=True)
        r = r / rsum
        ll = (m.ravel() + np.log(rsum.ravel())).sum()

        Nk = r.sum(axis=0)
        pi = np.clip(Nk / Nk.sum(), PI_MIN, 1 - PI_MIN); pi /= pi.sum()
        mu = (r * s[:, None]).sum(axis=0) / np.maximum(Nk, 1e-12)
        var = np.maximum((r * (s[:, None] - mu[None, :]) ** 2).sum(axis=0)
                         / np.maximum(Nk, 1e-12), VAR_MIN)
        if abs(ll - prev_ll) < TOL * max(1.0, abs(prev_ll)):
            break
        prev_ll = ll

    n_params = 3 * k - 1
    bic = -2 * ll + n_params * np.log(n)
    order = np.argsort(mu)
    return dict(mu=mu[order], var=var[order], pi=pi[order],
                ll=float(ll), bic=float(bic), k=k)


def fit_gmm_auto(s, ks=(2, 3)):
    """Fit for each k in ks and keep the lowest-BIC model. k=3 wins when the
    foreground is smeared/bimodal (roads under lighting/material change)."""
    best = None
    for k in ks:
        g = fit_gmm_1d(s, k=k)
        if g is not None and (best is None or g["bic"] < best["bic"]):
            best = g
    return best


def _gauss_crossing(mu0, v0, p0, mu1, v1, p1):
    """Prior-weighted Gaussian crossing between two adjacent components,
    returned as the root lying strictly between mu0<mu1 (Bayes boundary)."""
    a = 0.5 * (1.0 / v0 - 1.0 / v1)
    b = (mu1 / v1) - (mu0 / v0)
    C = np.log(p1 / p0) - 0.5 * np.log(v1 / v0)
    c = 0.5 * (mu0 * mu0 / v0 - mu1 * mu1 / v1) + C
    if abs(a) < 1e-12:
        return (-c / b) if abs(b) > 1e-12 else 0.5 * (mu0 + mu1)
    disc = b * b - 4 * a * c
    if disc <= 0:
        return 0.5 * (mu0 + mu1)
    r = np.sort([(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)])
    between = [x for x in r if mu0 < x < mu1]
    return between[0] if between else 0.5 * (mu0 + mu1)


def gmm_bayes_threshold(s: np.ndarray, ks=(2, 3)):
    """Return (threshold, info). threshold=+inf means 'no foreground'.

    Presence-based gate (NOT mode-separation): the tile has foreground only if
    the highest-mean component is a PROMINENT high-S mode. This is the road fix
    -- a faint/shaded road makes a shallow valley by design (semantic confusion
    compresses S), so a separation test would wrongly erase it. We instead ask
    whether a real high-S mode exists at all.

    For k=3 the top mode(s) above the deepest inter-mode valley are merged as
    foreground, so a smeared/bimodal road peak (asphalt+shadow) is not split."""
    s = np.asarray(s, dtype=np.float64).ravel(); s = s[np.isfinite(s)]
    g = fit_gmm_auto(s, ks=ks)
    if g is None:
        return np.inf, {"reason": "too_few_points"}
    mu, var, pi, k = g["mu"], g["var"], g["pi"], g["k"]

    # candidate boundaries = crossings between each adjacent pair of components
    crossings = [_gauss_crossing(mu[i], var[i], pi[i], mu[i + 1], var[i + 1], pi[i + 1])
                 for i in range(k - 1)]
    # the FG/BG split is the HIGHEST crossing (everything above it -> foreground);
    # merging any components above it handles a split foreground.
    thr = float(crossings[-1])

    # --- presence gate: is the top mode a prominent high-S peak? -------------
    # prominence of the top component relative to the dominant (max-weight) mode
    top = k - 1
    dom = int(np.argmax(pi))
    prom = pi[top] / max(pi[dom], 1e-9)
    fg_frac = float(np.mean(s >= thr)) if np.isfinite(thr) else 0.0
    present = (mu[top] > mu[dom]) and (prom >= PRESENCE_PROM or fg_frac >= MIN_FG_FRAC)
    if not present or fg_frac < MIN_FG_FRAC:
        return np.inf, {"reason": "no_prominent_fg_mode",
                        "prom": float(prom), "fg_frac": fg_frac, **_g(g)}
    return thr, {"reason": "ok", "prom": float(prom), "fg_frac": fg_frac, **_g(g)}


def _g(g):
    return {"mu": np.asarray(g["mu"]).tolist(), "var": np.asarray(g["var"]).tolist(),
            "pi": np.asarray(g["pi"]).tolist(), "k": int(g.get("k", len(g["mu"])))}


# ---------------------------------------------------------------------------
# Calibrated GMM voting method ("gmm_calibrated") -- benchmark-tuned variant of
# gmm_bayes_threshold with its own PRESENCE_PROM/MIN_FG_FRAC and a human-bias
# additive offset baked in (offset determined via insid3_benchmark.py's LOO
# calibration against real HITL logs). Uses local constants rather than the
# module globals above so it never perturbs the existing "gmm"/"auto" voters.
# ---------------------------------------------------------------------------
GMM_CAL_PRESENCE_PROM = 0.05
GMM_CAL_MIN_FG_FRAC   = 0.001
GMM_CAL_OFFSET        = -0.025


def gmm_bayes_threshold_calibrated(s: np.ndarray, ks=(2, 3), offset: float | None = None):
    """Same Bayes-crossing + presence-gate logic as gmm_bayes_threshold, but
    with benchmark-calibrated PRESENCE_PROM/MIN_FG_FRAC and an additive human-
    bias offset applied to the accepted threshold. See module docstring for
    the empty-tile presence gate rationale. ``offset`` defaults to the
    module-level GMM_CAL_OFFSET; pass a float to override per-call (e.g. from
    INSID3.voting_gmm_offset) without perturbing the module global."""
    if offset is None:
        offset = GMM_CAL_OFFSET
    s = np.asarray(s, dtype=np.float64).ravel(); s = s[np.isfinite(s)]
    g = fit_gmm_auto(s, ks=ks)
    if g is None:
        return np.inf, {"reason": "too_few_points"}
    mu, var, pi, k = g["mu"], g["var"], g["pi"], g["k"]

    crossings = [_gauss_crossing(mu[i], var[i], pi[i], mu[i + 1], var[i + 1], pi[i + 1])
                 for i in range(k - 1)]
    bayes_crossing = float(crossings[-1])

    top = k - 1
    dom = int(np.argmax(pi))
    prom = pi[top] / max(pi[dom], 1e-9)
    fg_frac = float(np.mean(s >= bayes_crossing)) if np.isfinite(bayes_crossing) else 0.0
    present = (mu[top] > mu[dom]) and (prom >= GMM_CAL_PRESENCE_PROM or fg_frac >= GMM_CAL_MIN_FG_FRAC)
    if not present or fg_frac < GMM_CAL_MIN_FG_FRAC:
        return np.inf, {"reason": "no_prominent_fg_mode",
                        "prom": float(prom), "fg_frac": fg_frac,
                        "bayes_crossing": bayes_crossing, **_g(g)}

    thr = bayes_crossing + offset
    return thr, {"reason": "ok", "prom": float(prom), "fg_frac": fg_frac,
                "bayes_crossing": bayes_crossing, "offset": offset, **_g(g)}


# ---------------------------------------------------------------------------
# Kittler-Illingworth minimum-error threshold (histogram, analytic fallback)
# ---------------------------------------------------------------------------
def kittler_illingworth(s: np.ndarray, bins: int = 256):
    s = np.asarray(s, dtype=np.float64).ravel(); s = s[np.isfinite(s)]
    if s.size < 8:
        return np.inf
    hist, edges = np.histogram(s, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    p = hist / max(hist.sum(), 1e-12)
    w = np.cumsum(p)                                   # P(class 0 up to t)
    mu = np.cumsum(p * centers)
    total_mu = mu[-1]
    J = np.full(bins, np.inf)
    for t in range(1, bins - 1):
        w0, w1 = w[t], 1 - w[t]
        if w0 < 1e-6 or w1 < 1e-6:
            continue
        m0 = mu[t] / w0
        m1 = (total_mu - mu[t]) / w1
        v0 = (p[:t + 1] * (centers[:t + 1] - m0) ** 2).sum() / w0
        v1 = (p[t + 1:] * (centers[t + 1:] - m1) ** 2).sum() / w1
        if v0 <= 0 or v1 <= 0:
            continue
        # Kittler-Illingworth criterion
        J[t] = (1 + 2 * (w0 * np.log(np.sqrt(v0)) + w1 * np.log(np.sqrt(v1)))
                - 2 * (w0 * np.log(w0) + w1 * np.log(w1)))
    return float(centers[int(np.argmin(J))])


# ---------------------------------------------------------------------------
# Triangle (Zack) method -- built for a dominant peak + a thin tail. Best cheap
# baseline for the thin-road case; far less biased than Otsu under imbalance.
# ---------------------------------------------------------------------------
def triangle(s: np.ndarray, bins: int = 256):
    s = np.asarray(s, dtype=np.float64).ravel(); s = s[np.isfinite(s)]
    if s.size < 8:
        return np.inf
    hist, edges = np.histogram(s, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    peak = int(np.argmax(hist))
    # foreground for high S -> tail is to the RIGHT of the peak
    end = len(hist) - 1
    if end <= peak:
        return np.inf
    x0, y0 = peak, hist[peak]
    x1, y1 = end, hist[end]
    # perpendicular distance from each bin (peak..end) to the line (x0,y0)-(x1,y1)
    xs = np.arange(peak, end + 1)
    ys = hist[peak:end + 1]
    num = np.abs((y1 - y0) * xs - (x1 - x0) * ys + x1 * y0 - y1 * x0)
    thr_bin = xs[int(np.argmax(num))]
    return float(centers[thr_bin])


def _kde_hist(s, bins=KDE_GRID):
    """Gaussian-smoothed histogram density on a grid (numpy-only KDE proxy).
    Small bandwidth on purpose so a thin minority mode survives smoothing."""
    s = np.asarray(s, dtype=np.float64).ravel(); s = s[np.isfinite(s)]
    lo, hi = np.quantile(s, [0.001, 0.999])
    grid = np.linspace(lo, hi, bins)
    hist, edges = np.histogram(s, bins=bins, range=(lo, hi), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    sigma = KDE_BW_SCALE * (np.quantile(s, 0.84) - np.quantile(s, 0.16)) / 2 + 1e-9
    dx = centers[1] - centers[0]
    half = max(1, int(3 * sigma / dx))
    kx = np.arange(-half, half + 1) * dx
    kern = np.exp(-0.5 * (kx / sigma) ** 2); kern /= kern.sum()
    dens = np.convolve(hist, kern, mode="same")
    return centers, dens


def kde_valley_from_right(s):
    """Prominence-gated valley search from the high-S end -- the defensible form
    of 'KDE first local minimum from the right'. Walks down from the top peak and
    returns the first local minimum whose depth clears VALLEY_PROM (so tail
    ripples are ignored). +inf if no qualifying valley (no thresholdable FG)."""
    centers, d = _kde_hist(s)
    n = len(d)
    # find local maxima and minima on the smoothed density
    is_min = np.r_[False, (d[1:-1] < d[:-2]) & (d[1:-1] < d[2:]), False]
    is_max = np.r_[False, (d[1:-1] > d[:-2]) & (d[1:-1] > d[2:]), False]
    max_idx = np.where(is_max)[0]
    min_idx = np.where(is_min)[0]
    if len(max_idx) < 2 or len(min_idx) < 1:
        return np.inf, {"reason": "no_valley"}
    # scan minima from the right; accept the first with enough prominence
    peak_h = d.max()
    for mi in min_idx[::-1]:
        left_max = d[max_idx[max_idx < mi]].max() if np.any(max_idx < mi) else 0
        right_max = d[max_idx[max_idx > mi]].max() if np.any(max_idx > mi) else 0
        flank = min(left_max, right_max)
        depth = (flank - d[mi]) / max(peak_h, 1e-9)
        if depth >= VALLEY_PROM and right_max > 0:
            return float(centers[mi]), {"reason": "ok", "depth": float(depth)}
    return np.inf, {"reason": "no_prominent_valley"}


# ---------------------------------------------------------------------------
# Otsu (baseline only -- biased under extreme imbalance; documented, not advised)
# ---------------------------------------------------------------------------
def otsu(s: np.ndarray, bins: int = 256):
    s = np.asarray(s, dtype=np.float64).ravel(); s = s[np.isfinite(s)]
    if s.size < 8:
        return np.inf
    hist, edges = np.histogram(s, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w = np.cumsum(hist).astype(np.float64); w /= w[-1]
    mu = np.cumsum(hist * centers) / hist.sum()
    mu_t = mu[-1]
    denom = w * (1 - w)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * w - mu) ** 2 / np.where(denom > 0, denom, np.nan)
    return float(centers[int(np.nanargmax(sigma_b))])


# ---------------------------------------------------------------------------
# Guarded 1D 2-means (cluster-level S_k thresholding -- see seed_strategies.py's
# _AsymmetricSeedStrategy.aggregate, which uses this in place of Otsu for the
# Final threshold on the K per-cluster S_k scores)
# ---------------------------------------------------------------------------
def _kmeans_1d_two_means(x: np.ndarray, max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 1D 2-means (Lloyd's algorithm, numpy only, no sklearn dep).

    Restarts Lloyd's algorithm from a handful of deterministic seed pairs
    (extremes, quartiles, median) and keeps the lowest-inertia result -- for
    1D data this matches ``sklearn.cluster.KMeans(n_clusters=2, n_init>=5)``
    up to label order, without adding a scikit-learn dependency to this
    module (see its "No third-party deps beyond numpy" note).

    Returns ``(labels, centers)`` with ``labels in {0, 1}`` and ``centers``
    sorted ascending, so label 1 is always the higher-mean cluster.
    """
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    seed_pairs = [(lo, hi), (q25, q75), (q50, hi), (lo, q50)]

    best_labels, best_centers, best_inertia = None, None, np.inf
    for c0, c1 in seed_pairs:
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


def kmeans_1d_threshold_guarded(
    scores: np.ndarray,
    min_r2: float = 0.60,
    absolute_bg_veto: float = 0.30,
    absolute_fg_pass: float = 0.70,
    return_info: bool = False,
):
    """Guarded 1D 2-means selector for a tile's K per-cluster combined scores.

    ``scores`` is S_k, shape (K,) -- one combined score per candidate cluster
    in the tile (see ``_combine_sk`` / ``_AsymmetricSeedStrategy.aggregate``).
    Returns a ``(K,)`` boolean keep-mask, replacing the Otsu threshold-compare
    (``S_k >= otsu(S_k) + FINAL_OTSU_OFFSET``) that used to drive this step.

    Guardrails (checked before clustering, and as a K<3 / weak-split fallback):
      - absolute background veto: if even the best cluster scores below
        ``absolute_bg_veto``, drop the whole tile (empty mask).
      - absolute foreground pass: if even the worst cluster scores above
        ``absolute_fg_pass``, keep the whole tile.
      - grey zone / K<3 / weak split (R^2 < ``min_r2``): fall back to a plain
        midpoint threshold, ``(absolute_bg_veto + absolute_fg_pass) / 2``.

    Otherwise: fit a 1D 2-means split (:func:`_kmeans_1d_two_means`) and, if
    it explains at least ``min_r2`` of the score variance (a real bimodal
    split, not two means dropped on unimodal noise), keep the higher-mean
    cluster's members.

    ``return_info=True`` additionally returns a diagnostics dict (for callers
    like the ridgeline/heatmap visualizers that want to show WHICH branch
    fired without re-deriving it): ``reason`` (one of ``"bg_veto"``,
    ``"fg_pass"``, ``"midpoint_fallback"``, ``"kmeans_split"``), ``r2``
    (``None`` unless a 2-means fit actually ran), ``centers`` (``None``
    unless a fit ran), and ``applied_thr`` (the scalar decision boundary --
    the midpoint threshold, or the midpoint between the two fitted centers
    for ``"kmeans_split"`` since a 1D 2-means assignment is exactly a
    threshold at that midpoint; ``None`` for ``"bg_veto"``/``"fg_pass"``,
    which have no single crossing point -- everything or nothing is kept
    regardless of where the mass sits).
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    K = scores.shape[0]
    midpoint_thresh = (absolute_bg_veto + absolute_fg_pass) / 2.0

    def _finish(mask: np.ndarray, reason: str, r2=None, centers=None, applied_thr=None):
        if not return_info:
            return mask
        return mask, {"reason": reason, "r2": r2, "centers": centers, "applied_thr": applied_thr}

    if K < 3:
        if np.max(scores) < absolute_bg_veto:
            return _finish(np.zeros(K, dtype=bool), "bg_veto")
        if np.min(scores) > absolute_fg_pass:
            return _finish(np.ones(K, dtype=bool), "fg_pass")
        return _finish(scores >= midpoint_thresh, "midpoint_fallback", applied_thr=midpoint_thresh)

    if np.max(scores) < absolute_bg_veto:
        return _finish(np.zeros(K, dtype=bool), "bg_veto")
    if np.min(scores) > absolute_fg_pass:
        return _finish(np.ones(K, dtype=bool), "fg_pass")

    labels, centers = _kmeans_1d_two_means(scores)
    ss_total = np.sum((scores - scores.mean()) ** 2)
    ss_within = np.sum((scores - centers[labels]) ** 2)
    r2 = 1.0 - ss_within / (ss_total + 1e-6)

    if r2 < min_r2:
        return _finish(scores >= midpoint_thresh, "midpoint_fallback", r2=r2, centers=centers,
                        applied_thr=midpoint_thresh)

    # centers sorted ascending -> label 1 is the high cluster; a 1D 2-means
    # nearest-center assignment is exactly a threshold at the two centers' midpoint.
    return _finish(labels == 1, "kmeans_split", r2=r2, centers=centers,
                    applied_thr=float(centers.mean()))


# ---------------------------------------------------------------------------
# strategy registry: method name -> callable(s) -> (threshold, info)
# ("auto" is not here -- it composes these voters with consensus-rescue logic
#  inside segment_scores). Mirrors the function-based strategy registry in
#  utils/vector_output.py: a dict maps the flag to the handler.
# ---------------------------------------------------------------------------
_THRESHOLD_STRATEGIES = {
    "gmm":            lambda s: gmm_bayes_threshold(s),
    "gmm_calibrated": lambda s: gmm_bayes_threshold_calibrated(s),
    "triangle": lambda s: (triangle(s), {"reason": "ok", "method": "triangle"}),
    "kde":      lambda s: kde_valley_from_right(s),
    "ki":       lambda s: (kittler_illingworth(s), {"reason": "ok", "method": "ki"}),
    "otsu":     lambda s: (otsu(s), {"reason": "ok", "method": "otsu"}),
}

VALID_METHODS = ("auto", *_THRESHOLD_STRATEGIES)


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def segment_scores(s, method: str = "auto", gmm_offset: float | None = None):
    """Given the 1D score vector s = pos_sim - bg_sim for one interaction,
    return (mask, threshold, info). mask[i]=True means patch i is foreground.
    An empty mask (all False) is the correct output for an empty/absent target
    (a lake not in this tile) -- distinct from a faint-but-present road.

    methods:
      "gmm"      k in (2,3) GMM Bayes boundary + presence gate  (primary)
      "triangle" Zack triangle -- dominant peak + thin tail       (thin roads)
      "kde"      prominence-gated valley from the right           (smeared FG)
      "ki"       Kittler-Illingworth minimum-error                (analytic)
      "otsu"     baseline only (imbalance-biased; not advised)
      "auto"     GMM primary; if it reports no FG, require UNANIMOUS triangle
                 AND (prominence-gated) KDE consensus before overriding the
                 empty verdict. KDE is the gatekeeper (it can veto with +inf);
                 triangle only refines the location. Rescues faint roads GMM
                 misses without hallucinating FG on empty tiles.
    """
    s = np.asarray(s, dtype=np.float64).ravel()
    if method == "auto":
        thr, info = gmm_bayes_threshold(s)
        if not np.isfinite(thr):
            # GMM found no prominent FG mode. Before overriding that "empty"
            # verdict we require UNANIMOUS consensus from the tail specialists,
            # not "whoever returned a number".
            #
            # Why unanimity, and why KDE is the gatekeeper: triangle() is purely
            # geometric -- on a single empty background bell it draws peak->tail
            # and ALWAYS reports a finite cut in the top few %, so it can never
            # veto an empty tile. kde_valley_from_right() is prominence-gated and
            # returns +inf when there is no real valley. So KDE must confirm a
            # valley EXISTS (finite); triangle then only refines WHERE. A prior
            # "if any finite" filter let triangle's hallucinated cut rescue empty
            # tiles after KDE's correct +inf veto was silently dropped -- that is
            # the bug this guards against.
            t_kde, kde_info = kde_valley_from_right(s)
            t_tri = triangle(s)
            if np.isfinite(t_kde) and np.isfinite(t_tri):
                # both specialists see structure -> trust the confirmed KDE
                # valley location (conservative: the higher of the two, so a
                # geometric over-cut can't widen the mask past the real valley).
                t = float(max(t_kde, t_tri))
                if np.mean(s >= t) >= MIN_FG_FRAC:
                    thr = t
                    info = {"reason": "rescued_by_consensus",
                            "triangle": float(t_tri), "kde": float(t_kde),
                            "kde_depth": kde_info.get("depth")}
            else:
                # KDE (or triangle) vetoes -> keep GMM's empty verdict.
                info = {**(info or {}), "rescue": "vetoed",
                        "triangle": float(t_tri) if np.isfinite(t_tri) else None,
                        "kde": None if not np.isfinite(t_kde) else float(t_kde),
                        "kde_reason": kde_info.get("reason")}
    elif method == "gmm_calibrated" and gmm_offset is not None:
        thr, info = gmm_bayes_threshold_calibrated(s, offset=gmm_offset)
    else:
        strat = _THRESHOLD_STRATEGIES.get(method)
        if strat is None:
            raise ValueError(f"unknown method: {method!r}; valid: {list(VALID_METHODS)}")
        thr, info = strat(s)
    mask = np.isfinite(s) & (s >= thr)
    return mask, thr, info


def segment_scores_torch(s, method: str = "gmm"):
    """Torch convenience wrapper: accepts a torch tensor, returns a bool tensor.
    The fit itself runs in numpy on CPU (1D, tiny); only the final compare is
    kept on-device if you pass a CUDA tensor back through your own >= thr."""
    import torch
    s_np = s.detach().float().cpu().numpy()
    mask, thr, info = segment_scores(s_np, method=method)
    return torch.as_tensor(mask, device=s.device), thr, info


if __name__ == "__main__":
    # self-check on synthetic Things/Stuff scenarios (RUN ON YOUR OWN MACHINE).
    # Each scene: (name, score vector). Expected FG count in the comment.
    rng = np.random.default_rng(0)
    def scene(bg_mu, bg_sd, n_bg, fgs):
        parts = [rng.normal(bg_mu, bg_sd, n_bg)]
        for mu, sd, n in fgs:
            parts.append(rng.normal(mu, sd, n))
        return np.concatenate(parts)

    scenes = {
        # lake: deep clean valley, ~10% fg              -> all methods find it
        "lake":        scene(-0.20, 0.08, 4500, [(+0.45, 0.05, 500)]),
        # thin bright road: 1.5% fg, right-tail bump     -> triangle/GMM ok, otsu bad
        "road_thin":   scene(-0.12, 0.09, 4925, [(+0.30, 0.04, 75)]),
        # faint/shaded road: fg shifted LEFT (sem. conf) -> shallow valley, must NOT erase
        "road_faint":  scene(-0.10, 0.10, 4900, [(+0.12, 0.05, 100)]),
        # smeared road: asphalt+shadow bimodal fg        -> k=3 GMM should merge
        "road_smear":  scene(-0.12, 0.09, 4800, [(+0.22, 0.03, 120), (+0.38, 0.03, 80)]),
        # empty tile: target absent, single bg mode      -> should return +inf
        "empty":       scene(-0.10, 0.10, 5000, []),
    }
    print(f"{'scene':11s} {'method':9s} {'thr':>7s} {'n_fg':>6s}  reason")
    for name, s in scenes.items():
        for m in ("auto", "gmm", "triangle", "kde", "otsu"):
            mask, thr, info = segment_scores(s, method=m)
            ts = f"{thr:+.3f}" if np.isfinite(thr) else "  +inf"
            print(f"{name:11s} {m:9s} {ts:>7s} {int(mask.sum()):6d}  {info.get('reason')}")
        print()
