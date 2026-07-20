"""
1D Gaussian Mixture Model Thresholding for INSID3
==================================================
Unsupervised, parameter-free 1D GMM to dynamically segment the contrastive
score S = pos_sim - bg_sim. Reliably finds the mathematical valley (Bayes
crossing) between background and foreground modes, protects against empty
tiles, and applies a calibrated human bias offset.

k is auto-selected in {2, 3} via BIC: k=2 for a clean bimodal split; k=3 lets
a smeared/bimodal foreground (e.g. asphalt+shadow under a road) be captured
by two high-mean components merged together as one foreground mode, rather
than being pulled back into the background estimate. A literal k=2-only fit
was benchmarked on real logged tiles at median Youden's J=0.000 (32% of
non-empty tiles got any detection at all); BIC-selected k in {2,3} reaches
J=0.322 (77% detected) with the same 0% empty-tile false-positive rate.

Algorithm Steps:
1. EM loop to fit a k-component Gaussian mixture (k in {2,3}, BIC-selected)
2. Find Bayes crossing (mathematical valley between the top two components)
3. Empty-tile protection via presence gating
4. Apply human bias calibration offset
5. Generate binary mask
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

# Constants & Tuned Hyperparameters (based on benchmark calibration)
KS = (2, 3)                 # candidate component counts; BIC picks the winner
PRESENCE_PROM = 0.05        # Minimum relative prominence for foreground peak
MIN_FG_FRAC = 0.001         # Minimum fraction of pixels required for target present
CALIBRATION_OFFSET = -0.025 # Human bias offset (permissiveness adjustment)

# EM Convergence Boundaries
MAX_ITER = 100
TOL = 1e-6
VAR_MIN = 1e-6
PI_MIN = 5e-3                # floor on either mixing weight

# Initialization quantiles (for imbalance-aware startup)
Q_LO = 0.50  # Background mean near the median
Q_HI = 0.97  # Foreground mean near a high quantile


@dataclass
class GMM1DResult:
    """Result of 1D GMM fitting."""
    mask: np.ndarray           # [T] boolean mask (True = foreground)
    threshold: float           # Final applied threshold
    bayes_crossing: float      # Raw Bayes crossing (before offset)
    final_threshold: float     # Threshold after calibration offset
    is_empty: bool             # Whether tile was rejected as empty
    diagnostics: dict          # Detailed info dict


def fit_gmm_1d(s: np.ndarray, k: int) -> dict | None:
    """
    Fit a k-component 1D GMM to score vector s via EM.

    Initialization (Imbalance-Aware):
    - Component means spread across quantiles [Q_LO..Q_HI] of S (background
      side near the median, foreground side near a high quantile) so EM does
      not start with every component buried in the majority mass.
    - Initial variances: global variance / k, capped at VAR_MIN
    - Initial weights: 1/k each

    EM Loop:
    - E-Step: Calculate log-probabilities (responsibilities) using Gaussian PDF
    - M-Step: Update weights, means, and variances via weighted averaging
    - Convergence: Break if log-likelihood change < TOL

    Returns dict with mu, var, pi, ll, bic, k (sorted ascending by mean;
    index 0 = lowest = background side) or None if too few points.
    """
    s = np.asarray(s, dtype=np.float64).ravel()
    s = s[np.isfinite(s)]
    n = s.size

    if n < 4 * k:
        return None

    # Imbalance-aware initialization
    qs = np.linspace(Q_LO, Q_HI, k)
    mu = np.quantile(s, qs).astype(np.float64)
    mu += 1e-6 * np.arange(k)  # Break ties

    var = np.full(k, max(s.var() / k, VAR_MIN))
    pi = np.full(k, 1.0 / k)

    prev_ll = -np.inf

    for iteration in range(MAX_ITER):
        # E-Step: Calculate responsibilities
        d = s[:, None] - mu[None, :]
        log_norm = -0.5 * (np.log(2 * np.pi * var)[None, :] + d * d / var[None, :])
        log_r = np.log(pi)[None, :] + log_norm

        # Numerically stable log-sum-exp
        m = log_r.max(axis=1, keepdims=True)
        r = np.exp(log_r - m)
        rsum = r.sum(axis=1, keepdims=True)
        r = r / rsum

        # Log-likelihood
        ll = (m.ravel() + np.log(rsum.ravel())).sum()

        # M-Step: Update parameters
        Nk = r.sum(axis=0)
        pi = np.clip(Nk / Nk.sum(), PI_MIN, 1 - PI_MIN)
        pi /= pi.sum()

        mu = (r * s[:, None]).sum(axis=0) / np.maximum(Nk, 1e-12)
        var = np.maximum(
            (r * (s[:, None] - mu[None, :]) ** 2).sum(axis=0) / np.maximum(Nk, 1e-12),
            VAR_MIN
        )

        # Convergence check
        if abs(ll - prev_ll) < TOL * max(1.0, abs(prev_ll)):
            break
        prev_ll = ll

    n_params = 3 * k - 1
    bic = -2 * ll + n_params * np.log(n)

    # Sort components by mean (component 0 = background, component k-1 = top FG)
    order = np.argsort(mu)

    return {
        'mu': mu[order],
        'var': var[order],
        'pi': pi[order],
        'll': float(ll),
        'bic': float(bic),
        'k': k,
        'n_iter': iteration + 1,
    }


def fit_gmm_auto(s: np.ndarray, ks=KS) -> dict | None:
    """Fit for each k in ks and keep the lowest-BIC model. k=3 wins when the
    foreground is smeared/bimodal (e.g. asphalt+shadow under a road)."""
    best = None
    for k in ks:
        g = fit_gmm_1d(s, k=k)
        if g is not None and (best is None or g['bic'] < best['bic']):
            best = g
    return best


def _gauss_crossing(mu0: float, v0: float, p0: float,
                    mu1: float, v1: float, p1: float) -> float:
    """
    Find exact intersection of two weighted Gaussian curves (Bayes crossing).

    Solves: p0 * N(x; μ₀, σ₀²) = p1 * N(x; μ₁, σ₁²)
    Which becomes: ax² + bx + c = 0

    Returns the root lying strictly between μ₀ and μ₁.
    Fallback to midpoint if no valid root exists.
    """
    a = 0.5 * (1.0 / v0 - 1.0 / v1)
    b = (mu1 / v1) - (mu0 / v0)
    C = np.log(p1 / p0) - 0.5 * np.log(v1 / v0)
    c = 0.5 * (mu0 * mu0 / v0 - mu1 * mu1 / v1) + C

    # Handle degenerate case: a ≈ 0 (linear equation)
    if abs(a) < 1e-12:
        return (-c / b) if abs(b) > 1e-12 else 0.5 * (mu0 + mu1)

    # Quadratic formula
    disc = b * b - 4 * a * c
    if disc <= 0:
        return 0.5 * (mu0 + mu1)

    root1 = (-b - np.sqrt(disc)) / (2 * a)
    root2 = (-b + np.sqrt(disc)) / (2 * a)

    # Select root between the two means
    candidates = [x for x in (root1, root2) if mu0 < x < mu1]
    return candidates[0] if candidates else 0.5 * (mu0 + mu1)


def _responsibilities(s: np.ndarray, mu: np.ndarray, var: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Posterior component responsibility for every point (the E-step math
    fit_gmm_1d uses internally but does not return; recomputed here for the
    hard component assignment in analyze_scores)."""
    s = np.asarray(s, dtype=np.float64).ravel()
    d = s[:, None] - mu[None, :]
    log_norm = -0.5 * (np.log(2 * np.pi * var)[None, :] + d * d / var[None, :])
    log_r = np.log(pi)[None, :] + log_norm
    m = log_r.max(axis=1, keepdims=True)
    r = np.exp(log_r - m)
    return r / r.sum(axis=1, keepdims=True)


# Hard floor on the candidate score itself: even a patch hard-assigned to the
# highest-mean GMM component is only ever selected if its raw score also
# clears this bar. Protects against a degenerate fit (e.g. a near-empty tile
# where the "foreground" component's mean sits barely above background)
# hard-assigning low-confidence patches as candidates just because they won
# the responsibility argmax. 0.0 would recover the old GMM-only behavior.
ANALYZE_SCORES_MIN_SCORE = 0.25

# Pre-GMM spatial smoothing: a 3x3 MEDIAN filter applied to the score map
# (reshaped to its (H, W) patch grid) BEFORE it's raveled and fit. Within a
# mode it averages away noise like the bilateral filter it replaced, but has
# no range/color term -- it doesn't distinguish a real foreground/background
# edge from noise, so patches within one step of a boundary get pulled toward
# whichever side is locally more common. Lone-noise suppression on the
# selection itself still rests on the ANALYZE_SCORES_MIN_SCORE floor + the GMM
# component assignment (and, for the final mask, the downstream seed/
# aggregation vetoes). Only applied when a caller passes ``spatial_shape``
# (opt-in: this function is also used on already-1D pooled scores with no
# natural 2D layout). False = off.
ANALYZE_SCORES_SMOOTH = True


def _median_filter_3x3(img: np.ndarray) -> np.ndarray:
    """3x3 median filter for a small 2D score grid (pure NumPy).

    Edge handling replicates the border (matches the bilateral filter this
    replaced). O(9 · H·W) with vectorized shifts -- trivial for the 64x64
    patch grids this smooths, and keeps this module free of an OpenCV/
    scikit-image dependency.
    """
    padded = np.pad(img, 1, mode="edge")
    H, W = img.shape
    stack = np.stack(
        [padded[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)],
        axis=0,
    )
    return np.median(stack, axis=0)


def analyze_scores(s: np.ndarray, ks: tuple[int, ...] = (2, 3, 4),
                    min_score: float = ANALYZE_SCORES_MIN_SCORE,
                    spatial_shape: tuple[int, int] | None = None,
                    smooth: bool = ANALYZE_SCORES_SMOOTH) -> dict | None:
    """BIC-select k in `ks`, hard-assign every patch to its most-responsible
    component, and take the highest-mean component as foreground -- gated by
    a hard minimum on the raw score (``min_score``, default
    ``ANALYZE_SCORES_MIN_SCORE``): a patch must BOTH win the component
    argmax AND score >= ``min_score`` to be selected.

    When ``spatial_shape=(H, W)`` is given (H*W must equal ``s.size``) and
    ``smooth`` is True (default ``ANALYZE_SCORES_SMOOTH``), ``s`` is reshaped
    to its patch grid and passed through a 3x3 median filter BEFORE fitting/
    thresholding -- see ``ANALYZE_SCORES_SMOOTH``'s docstring for why. The GMM
    fit, hard-assignment, and ``min_score`` gate all then run on the SMOOTHED
    array, not the raw one; the smoothed array is also returned (as
    ``"smoothed_scores"``) so callers that want to visualize it don't need to
    recompute the filter themselves. ``spatial_shape=None`` (default) skips
    smoothing entirely -- unchanged behavior for callers with no natural 2D
    layout (e.g. scores already pooled across tiles).

    This is the "component-assignment" foreground selector (no Bayes-crossing
    threshold, no presence gate, no calibration offset) shared by the
    hybrid_cluster_tbs pipeline: the external ablation scripts
    (visualize_patch_scores / insid3_hybrid_cluster_tbs_geojson /
    insid3_new_strategies_visual) AND the INSID3 model's native
    candidate_method='hybrid_cluster_tbs' both call THIS function so their
    selections match bit-for-bit. Keep it here (torch-free) as the single
    source of truth; do not fork a second copy.
    """
    s = np.asarray(s, dtype=np.float64).ravel()
    if spatial_shape is not None and smooth:
        H, W = spatial_shape
        if H * W != s.size:
            raise ValueError(f"spatial_shape {spatial_shape} (H*W={H * W}) doesn't match s.size={s.size}")
        s = _median_filter_3x3(s.reshape(H, W)).ravel()
    gmm = fit_gmm_auto(s, ks=ks)
    if gmm is None:
        return None
    mu, var, pi, k = gmm["mu"], gmm["var"], gmm["pi"], gmm["k"]
    resp = _responsibilities(s, mu, var, pi)
    hard_labels = resp.argmax(axis=1)
    fg_idx = k - 1  # mu is sorted ascending -> highest mean is last
    dominant_idx = int(np.argmax(pi))
    selected = (hard_labels == fg_idx) & (s >= min_score)
    bayes_crossing = _gauss_crossing(mu[k - 2], var[k - 2], pi[k - 2], mu[k - 1], var[k - 1], pi[k - 1])
    return {
        "smoothed_scores": s,
        "gmm": gmm, "mu": mu, "var": var, "pi": pi, "k": k,
        "hard_labels": hard_labels, "fg_idx": fg_idx, "dominant_idx": dominant_idx,
        "selected": selected, "bayes_crossing": bayes_crossing, "min_score": min_score,
    }


def gmm_segment(s: np.ndarray) -> GMM1DResult:
    """
    Segment contrastive scores using 1D GMM + presence gating + calibration.

    Algorithm:
    1. Fit k in {2,3} component GMM via EM, BIC-select the winner
    2. Find Bayes crossing (valley between the top two components: everything
       above it is foreground, so a smeared/bimodal FG spanning two high-mean
       components under k=3 is merged rather than split)
    3. Check presence via prominence & fraction gates (protect empty tiles)
    4. Apply calibration offset for human bias
    5. Generate binary mask

    Returns GMM1DResult with mask, thresholds, and diagnostics.
    """
    s = np.asarray(s, dtype=np.float64).ravel()
    s = s[np.isfinite(s)]
    n = s.size

    diagnostics = {
        'n_patches': n,
        's_min': float(np.min(s)) if n > 0 else np.nan,
        's_max': float(np.max(s)) if n > 0 else np.nan,
        's_mean': float(np.mean(s)) if n > 0 else np.nan,
        's_median': float(np.median(s)) if n > 0 else np.nan,
    }

    # Fit GMM (BIC-selected k in {2,3})
    gmm = fit_gmm_auto(s, ks=KS)
    if gmm is None:
        diagnostics['failure_reason'] = 'too_few_points'
        return GMM1DResult(
            mask=np.zeros(n, dtype=bool),
            threshold=np.inf,
            bayes_crossing=np.inf,
            final_threshold=np.inf,
            is_empty=True,
            diagnostics=diagnostics,
        )

    mu, var, pi, k = gmm['mu'], gmm['var'], gmm['pi'], gmm['k']
    diagnostics.update({
        'gmm_mu': [float(x) for x in mu],
        'gmm_var': [float(x) for x in var],
        'gmm_pi': [float(x) for x in pi],
        'gmm_ll': gmm['ll'],
        'gmm_bic': gmm['bic'],
        'gmm_k': k,
        'gmm_iterations': gmm['n_iter'],
    })

    # Bayes crossing: threshold between the top two components (mu[k-2], mu[k-1]).
    # Everything above it is foreground, so a k=3 smeared/bimodal FG (two high
    # components) is merged as one mode instead of being split.
    bayes_crossing = _gauss_crossing(mu[k - 2], var[k - 2], pi[k - 2],
                                     mu[k - 1], var[k - 1], pi[k - 1])
    diagnostics['bayes_crossing'] = float(bayes_crossing)

    # Presence Gating: Empty-Tile Protection
    # ============================================
    # Foreground is the top (highest-mean) component.
    top_idx = k - 1
    dominant_idx = int(np.argmax(pi))   # component holding the majority of the mass

    # Calculate prominence: π[top] / max(π[dominant], 1e-9)
    prominence = pi[top_idx] / max(pi[dominant_idx], 1e-9)

    # Calculate provisional foreground fraction
    fg_frac = float(np.mean(s >= bayes_crossing)) if np.isfinite(bayes_crossing) else 0.0

    diagnostics['prominence'] = float(prominence)
    diagnostics['fg_frac_raw'] = fg_frac

    # Empty tiles are single unimodal blobs: EM still splits them into k
    # components, but the highest-mean one frequently ends up holding the
    # MAJORITY of the mass (dominant_idx == top_idx) rather than being a
    # distinct minority peak. That is the true empty-tile signature -- a raw
    # weight ratio alone does not catch it (pi[top]/pi[dom] can exceed 1.0 on
    # empty tiles when the "foreground" component absorbs most of the mass).
    # So the top component must both be a minority AND clear the
    # prominence/fg_frac bar to be accepted as real foreground.
    top_is_minority = mu[top_idx] > mu[dominant_idx]
    presence_check = top_is_minority and (
        (prominence >= PRESENCE_PROM) or (fg_frac >= MIN_FG_FRAC)
    )

    if not presence_check or fg_frac < MIN_FG_FRAC:
        diagnostics['gate_result'] = 'rejected_as_empty'
        return GMM1DResult(
            mask=np.zeros(n, dtype=bool),
            threshold=np.inf,
            bayes_crossing=bayes_crossing,
            final_threshold=np.inf,
            is_empty=True,
            diagnostics=diagnostics,
        )

    diagnostics['gate_result'] = 'passed'

    # Calibration Offset: Apply human bias adjustment
    # ===============================================
    final_threshold = bayes_crossing + CALIBRATION_OFFSET
    diagnostics['calibration_offset'] = CALIBRATION_OFFSET
    diagnostics['final_threshold'] = float(final_threshold)

    # Generate Binary Mask
    mask = np.isfinite(s) & (s >= final_threshold)
    diagnostics['fg_frac_final'] = float(mask.mean())

    return GMM1DResult(
        mask=mask,
        threshold=final_threshold,
        bayes_crossing=bayes_crossing,
        final_threshold=final_threshold,
        is_empty=False,
        diagnostics=diagnostics,
    )


if __name__ == "__main__":
    # Self-check: test on synthetic scenarios
    print("=" * 70)
    print("GMM 1D Thresholding - Self-Check")
    print("=" * 70)

    rng = np.random.default_rng(42)

    def make_scene(bg_mu, bg_sd, n_bg, fgs):
        parts = [rng.normal(bg_mu, bg_sd, n_bg)]
        for mu, sd, n in fgs:
            parts.append(rng.normal(mu, sd, n))
        return np.concatenate(parts)

    scenes = {
        'Lake (deep valley, ~10% FG)':
            make_scene(-0.20, 0.08, 4500, [(+0.45, 0.05, 500)]),
        'Thin road (1.5% FG, right-tail)':
            make_scene(-0.12, 0.09, 4925, [(+0.30, 0.04, 75)]),
        'Faint road (shallow valley)':
            make_scene(-0.10, 0.10, 4900, [(+0.12, 0.05, 100)]),
        'Smeared road (bimodal FG)':
            make_scene(-0.12, 0.09, 4800, [(+0.22, 0.03, 120), (+0.38, 0.03, 80)]),
        'Empty tile (no FG)':
            make_scene(-0.10, 0.10, 5000, []),
    }

    print(f"\n{'Scene':<32s} {'k':>3s} {'Bayes':>8s} {'FG%':>8s} {'Empty?':>8s}")
    print("-" * 70)

    for name, s in scenes.items():
        result = gmm_segment(s)
        fg_pct = 100.0 * result.diagnostics['fg_frac_final']
        bayes = result.diagnostics['bayes_crossing']
        bayes_str = f"{bayes:+.3f}" if np.isfinite(bayes) else "  +inf"
        empty_str = "Yes" if result.is_empty else "No"
        fg_str = f"{fg_pct:>6.2f}%"
        k_used = result.diagnostics.get('gmm_k', '-')
        print(f"{name:<32s} {k_used:>3} {bayes_str:>8s} {fg_str:>8s} {empty_str:>8s}")

    print()
