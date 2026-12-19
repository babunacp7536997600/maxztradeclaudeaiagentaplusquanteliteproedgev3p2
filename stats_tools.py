"""Honest-statistics helpers: trades that close on the same day/week are NOT independent (they share the market move),
so confidence intervals are bootstrapped over time-clusters, and best-of-N parameter searches are penalised."""
from __future__ import annotations
import math
from statistics import NormalDist
import numpy as np
import pandas as pd


def week_clusters(dates) -> np.ndarray:
    """Integer cluster id = ISO week of each date."""
    p = pd.to_datetime(pd.Series(dates)).dt.to_period("W")
    return pd.factorize(p)[0]


def cluster_bootstrap(values, clusters, stat: str = "mean", n_boot: int = 600, seed: int = 7, alpha: float = 0.05):
    """Percentile CI of mean(values) (or share of values>0 for stat='winrate') resampling whole clusters. -> (low, high) or (None, None)."""
    v = np.asarray(values, float)
    c = np.asarray(clusters)
    ok = np.isfinite(v)
    v, c = v[ok], c[ok]
    if len(v) < 20:
        return None, None
    ids = np.unique(c)
    if len(ids) < 5:
        return None, None
    x = (v > 0).astype(float) if stat == "winrate" else v
    sums = np.array([x[c == i].sum() for i in ids])
    cnts = np.array([(c == i).sum() for i in ids], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    est = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.quantile(est, [alpha / 2, 1 - alpha / 2])
    scale = 100.0 if stat == "winrate" else 1.0
    return float(lo * scale), float(hi * scale)


def z_for_trials(n_trials: int, alpha: float = 0.05) -> float:
    """Sidak-adjusted two-sided z when the best of `n_trials` configurations was picked."""
    k = max(int(n_trials), 1)
    a = 1 - (1 - alpha) ** (1.0 / k)
    return NormalDist().inv_cdf(1 - a / 2)


def wilson(wins: int, n: int, z: float = 1.96):
    if n <= 0:
        return None, None
    p = wins / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, (centre - half) * 100), min(100.0, (centre + half) * 100)


def deflated_note(n_trials: int) -> str:
    return (f"Best of {n_trials} tried configurations: the interval is widened (Sidak z={z_for_trials(n_trials):.2f} instead of 1.96) "
            "because picking the winner of many tries inflates results.") if n_trials > 1 else ""
