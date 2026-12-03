"""Hazard index, Jenks natural breaks and bootstrap stability."""
import numpy as np


def jenks_breaks(x, k=5, decimals=3):
    """Fisher-Jenks optimal breaks (minimum within-class sum of squares).
    Values are rounded to `decimals` and weighted by their count, which makes the exact
    dynamic programme fast; the rounding (0.001 on a 0-1 index) does not affect the classes."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    v, w = np.unique(np.round(x, decimals), return_counts=True)
    m = len(v)
    if m <= k:
        return np.r_[v.min(), v]
    W = np.r_[0, np.cumsum(w)]; S1 = np.r_[0, np.cumsum(w * v)]; S2 = np.r_[0, np.cumsum(w * v * v)]

    def ssd(i, j):          # segment v[i..j] inclusive, i array, j scalar
        ww = W[j + 1] - W[i]; s1 = S1[j + 1] - S1[i]; s2 = S2[j + 1] - S2[i]
        return s2 - s1 * s1 / ww
    D = np.full((k, m), np.inf); B = np.zeros((k, m), int)
    D[0] = ssd(np.zeros(m, int), np.arange(m))
    for c in range(1, k):
        for j in range(c, m):
            i = np.arange(c, j + 1)                     # first index of last class
            cost = D[c - 1, i - 1] + ssd(i, j)
            b = np.argmin(cost); D[c, j] = cost[b]; B[c, j] = i[b]
    # back-track
    idx = []; j = m - 1
    for c in range(k - 1, 0, -1):
        i = B[c, j]; idx.append(i); j = i - 1
    starts = sorted(idx)
    upper = [v[s - 1] for s in starts] + [v[-1]]
    return np.r_[v[0], upper]


def classify(x, breaks):
    """Classes 1..k with upper-inclusive breaks (as in mapclassify)."""
    c = np.searchsorted(breaks[1:-1], x, side='left') + 1
    return np.where(np.isfinite(x), c, 0)


def minmax(a):
    lo, hi = np.nanmin(a), np.nanmax(a)
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def hazard_components(S, thr=-1.0):
    """S: (n_seasons, n_pixels) seasonal-mean SMDI. Returns frequency, severity, mean-rule index,
    and the expected drought magnitude per season (frequency x severity, = mean of max(0,-S) over drought seasons)."""
    d = S <= thr
    freq = d.mean(0)
    with np.errstate(invalid='ignore'):
        sev = np.where(d.any(0), np.nansum(np.where(d, -S, 0), 0) / np.maximum(d.sum(0), 1), 0.0)
    H = 0.5 * (minmax(freq) + minmax(sev))
    mag = freq * sev
    return freq, sev, H, mag


def bootstrap_stability(S, index_fn, B=200, k=5, seed=0):
    """Resample season-years with replacement; return per-pixel modal-class agreement with the
    full-record classes, the share of pixels keeping their class, P(Very High) per pixel, and the
    Spearman correlation of each replicate index with the full-record index."""
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    base = index_fn(S); br = jenks_breaks(base, k); cb = classify(base, br)
    same = np.zeros(S.shape[1]); vh = np.zeros(S.shape[1]); rhos = []; keep = []; adj = []
    for _ in range(B):
        ii = rng.integers(0, S.shape[0], S.shape[0])
        h = index_fn(S[ii]); c = classify(h, jenks_breaks(h, k))
        same += (c == cb); vh += (c == k)
        keep.append(np.mean(c == cb)); adj.append(np.mean(np.abs(c - cb) <= 1))
        rhos.append(spearmanr(h, base)[0])
    return dict(base_class=cb, p_same=same / B, p_veryhigh=vh / B,
                share_same=np.mean(keep), share_adjacent=np.mean(adj), rho_median=np.median(rhos),
                rho_p05=np.percentile(rhos, 5), rho_p95=np.percentile(rhos, 95))
