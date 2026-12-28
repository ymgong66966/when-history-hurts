"""Percentile bootstrap, resampled by user, shared by the self-check build
and the generic rank-parquet decomposition script.

In JDsearch one session == one user (session_id maps 1:1 to user_key), so
"bootstrap by user" and "bootstrap by session" are the same resampling unit
here. The helper still takes an explicit user key per value so it works
unchanged if a future input has >1 session per user.
"""
from __future__ import annotations

import numpy as np


def bootstrap_mean_ci(values: np.ndarray, users: np.ndarray, B: int = 1000, seed: int = 0):
    """95% percentile CI on mean(values), resampling whole users with replacement.

    values: 1-D float array, one entry per query.
    users: 1-D array (same length), the user/session key each value belongs to.
    Returns (lo, hi) rounded to 4 decimals. If there is 1 or 0 users, returns
    (mean, mean).
    """
    values = np.asarray(values, dtype=np.float64)
    users = np.asarray(users)
    uniq, inv = np.unique(users, return_inverse=True)
    n_users = len(uniq)
    if n_users <= 1:
        m = float(values.mean()) if len(values) else float("nan")
        return round(m, 4), round(m, 4)

    sums = np.zeros(n_users, dtype=np.float64)
    counts = np.zeros(n_users, dtype=np.float64)
    np.add.at(sums, inv, values)
    np.add.at(counts, inv, 1.0)
    per_user_mean = sums / counts  # one query-weighted mean per user

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_users, size=(B, n_users))
    # weight by each resampled user's own query count so the bootstrap mean
    # stays a query-weighted mean, matching the point estimate's weighting.
    boot_means = (per_user_mean[draws] * counts[draws]).sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)
