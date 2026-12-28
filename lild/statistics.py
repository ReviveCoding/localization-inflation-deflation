"""Paired tests on cluster sums and Holm adjustment across hypotheses.

The public tables contain aggregate estimates. Resampling requires the
paired sums and sample sizes for each cluster.
"""

import numpy as np
from scipy.stats import t as student


def area(d):
    return np.prod(1 + d[..., :2] + d[..., 2:], axis=-1)


def region(d, y):
    a, g = area(d), area(y)
    m = np.minimum(d, y)
    t = np.maximum(0, 1 + m[..., :2] + m[..., 2:]).prod(axis=-1)
    return np.stack([t / g, t / a, t / (g + a - t)], axis=-1), t


def trade(y, d):
    f0, t0 = region(0 * d, y)
    f, t = region(d, y)
    x = t - t0
    b = area(d) - 1 - x
    u = 1 + area(y) - t0
    z = np.stack(
        [
            x / area(y),
            ((1 - f0[..., 1]) * x - f0[..., 1] * b) / (1 + x + b),
            (x - f0[..., 2] * b) / (u + b),
        ],
        -1,
    )
    np.testing.assert_allclose(f - f0, z, atol=2e-12)
    assert np.all(f[..., 2] >= f[..., 0] + f[..., 1] - 1 - 1.0e-12)
    return f - f0, x


def holm(p):
    p = np.asarray([v if v is not None and np.isfinite(v) else 1 for v in p], float)
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Expected finite p-values between zero and one")
    idx = np.argsort(p, kind="stable")
    q = np.empty_like(p)
    q[idx] = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[idx]))
    return q


def iut_from_group_sums(sizes, sums, draws=999999, seed=1501, block=128):
    """Return the unadjusted p-value for a joint claim across K endpoints.

    Align the G cluster sizes with the rows of the G x K difference sums.
    The study used 999,999 draws for primary comparisons and 9,999,999 for
    the secondary panel. Return None for insufficient support or zero variance.
    """
    n = np.asarray(sizes, float)
    S = np.asarray(sums, float)
    G = len(n)
    if (
        n.ndim != 1
        or S.ndim != 2
        or S.shape[0] != G
        or S.shape[1] == 0
        or not (
            np.isfinite(n).all()
            and np.isfinite(S).all()
            and (n >= 1).all()
            and (n == np.round(n)).all()
        )
    ):
        raise ValueError("Check the cluster sizes and the matrix of paired differences")
    N = n.sum()
    if min(G, N**2 / (n @ n), np.count_nonzero(abs(S) > 1e-12, axis=0).min()) < 20:
        return None
    mu = S.sum(0) / N
    U = S - n[:, None] * mu
    ss = (U * U).sum(0)
    se = np.sqrt(G * ss / (G - 1)) / N
    if np.any(se <= 1e-15):
        return None
    T = mu / se
    p_t = student.sf(T, G - 1)
    hits = np.zeros_like(T, dtype=np.int64)
    rng = np.random.default_rng(seed)
    for k in range(0, draws, block):
        signs = rng.integers(0, 2, size=(min(block, draws - k), G), dtype=np.int8) * 2 - 1
        z = signs @ U
        zbar = z / N
        var = ss - 2 * zbar * (signs @ (U * n[:, None])) + zbar**2 * (n @ n)
        den = np.sqrt(np.maximum(var, 0) * G / (G - 1))
        hits += np.sum((z >= T * den) | (den <= 0), axis=0)
    return float(np.max(np.maximum(p_t, (hits + 1) / (draws + 1))))
