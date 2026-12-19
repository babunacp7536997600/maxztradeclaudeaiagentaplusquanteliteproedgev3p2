"""Isotonic (monotone) probability calibration without scikit-learn: pool-adjacent-violators on binned hit counts."""
from __future__ import annotations
import numpy as np

BIN_W = 2           # |score| bin width
N_BINS = 50         # 0..100


def new_bins() -> dict:
    return {"BUY": [np.zeros(N_BINS), np.zeros(N_BINS)], "SELL": [np.zeros(N_BINS), np.zeros(N_BINS)]}   # [hits, counts]


def add_bins(bins: dict, side: str, abs_score, hit):
    """abs_score, hit are aligned 1-d arrays of the signals of one asset (hit = 1 if the call was right)."""
    a = np.asarray(abs_score, float)
    h = np.asarray(hit, float)
    m = np.isfinite(a) & np.isfinite(h) & (a > 0)
    if not m.any():
        return
    idx = np.clip((a[m] // BIN_W).astype(int), 0, N_BINS - 1)
    np.add.at(bins[side][0], idx, h[m])
    np.add.at(bins[side][1], idx, 1.0)


def pav(y, w):
    """Weighted pool-adjacent-violators -> non-decreasing fit."""
    y = list(map(float, y)); w = list(map(float, w))
    blocks = []   # [value, weight, count]
    for yi, wi in zip(y, w):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop(); v1, w1, c1 = blocks.pop()
            ww = w1 + w2
            blocks.append([(v1 * w1 + v2 * w2) / ww if ww else 0.0, ww, c1 + c2])
    out = []
    for v, _, c in blocks:
        out += [v] * c
    return np.array(out)


def fit(bins_side, min_n: int = 1):
    """Return dict(centers, p, n) (probabilities in %), or None when there is no data."""
    hits, cnt = bins_side
    m = cnt >= min_n
    if m.sum() < 3:
        return None
    centers = (np.arange(N_BINS) * BIN_W + BIN_W / 2.0)[m]
    rate = hits[m] / cnt[m]
    p = pav(rate, cnt[m]) * 100.0
    return {"centers": centers, "p": p, "n": cnt[m]}


def predict(model, abs_score: float):
    """(probability %, support n) for a given |score|; interpolates between bin centres, flat outside."""
    if not model:
        return None, 0
    c, p, n = model["centers"], model["p"], model["n"]
    pr = float(np.interp(abs_score, c, p))
    j = int(np.argmin(np.abs(c - abs_score)))
    return pr, int(n[j])


def isotonic_map(x, y):
    """Fit isotonic regression of y (0/1) on x (e.g. model score in 0..1) -> callable.  Used to calibrate ML meta-label scores."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    # compress into <=200 quantile buckets to keep it fast and smooth
    k = min(200, max(len(x) // 20, 5))
    edges = np.unique(np.quantile(x, np.linspace(0, 1, k + 1)))
    b = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    xs, ys, ws = [], [], []
    for i in range(len(edges) - 1):
        mm = b == i
        if mm.any():
            xs.append(x[mm].mean()); ys.append(y[mm].mean()); ws.append(mm.sum())
    fit_y = pav(ys, ws)
    xs = np.array(xs)
    return lambda v: np.interp(np.asarray(v, float), xs, fit_y)
