"""Small-sample and count statistics. Descriptive and inferential only: no models, no forecasts."""
import math
import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(mid - half, 0.0), min(mid + half, 1.0)


def binom_upper(k, n, p):
    """Exact P(X >= k) for Binomial(n, p), with 0 < p < 1."""
    if k <= 0:
        return 1.0
    pmf = lambda i: math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                             + i * math.log(p) + (n - i) * math.log1p(-p))
    if k <= n * p:
        return max(0.0, 1 - sum(pmf(i) for i in range(k)))
    total = 0.0
    for i in range(k, n + 1):
        term = pmf(i)
        total += term
        if term <= total * 1e-12:
            break
    return min(total, 1.0)


def holm(p):
    """Holm step-down adjusted p-values, in the original order."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def bank_tests(ipo):
    """Each bank's TD rate against the pooled rate. Counts are rebuilt from rounded percentages."""
    d = ipo[["bank", "mandates", "td_pct"]].dropna()
    d = d[d["mandates"] > 0].copy()
    d["failures"] = (d["mandates"] * d["td_pct"] / 100).round().astype(int)
    pooled = d["failures"].sum() / d["mandates"].sum()
    ci = [wilson(k, n) for k, n in zip(d["failures"], d["mandates"])]
    d["low_95"], d["high_95"] = [100 * c[0] for c in ci], [100 * c[1] for c in ci]
    d["expected"] = d["mandates"] * pooled
    d["p_value"] = ([binom_upper(int(k), int(n), pooled) for k, n in zip(d["failures"], d["mandates"])]
                    if 0 < pooled < 1 else 1.0)
    d["p_holm"] = holm(d["p_value"])
    d["above_pooled"] = d["p_holm"] < 0.05
    return d.sort_values(["p_holm", "td_pct"], ascending=[True, False]), 100 * pooled


def bootstrap_median_ci(x, reps=10000, seed=0):
    x = np.asarray(pd.Series(x).dropna(), float)
    if not len(x):
        return np.nan, np.nan
    meds = np.median(np.random.default_rng(seed).choice(x, (reps, len(x))), axis=1)
    return tuple(np.quantile(meds, [.025, .975]))


def permutation_median_test(a, b, reps=10000, seed=0):
    """Two-sided p-value for a difference in medians."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return np.nan, np.nan
    obs = np.median(a) - np.median(b)
    pool, rng = np.concatenate([a, b]), np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        s = rng.permutation(pool)
        hits += abs(np.median(s[:len(a)]) - np.median(s[len(a):])) >= abs(obs) - 1e-12
    return float(obs), (hits + 1) / (reps + 1)
