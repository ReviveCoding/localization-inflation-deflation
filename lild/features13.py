"""LI 1.3 candidate summaries. The output is 84 float64 values, no targets.

Indices in each four-vector are left, top, right, bottom. Positive values
describe outward movement, in units of the anchor's width or height.
"""

import math
import zlib
import numpy as np

blocks = dict(
    base=slice(0, 12),
    counts=slice(12, 20),
    geom=slice(20, 48),
    max=slice(48, 52),
    joint=slice(52, 68),
    perm=slice(68, 84),
)
N_FEATURES = blocks["perm"].stop


def features(row):
    """Use ID only to randomize score assignment for a paired negative control."""
    x0, y0, x1, y1 = row["baseline"]
    W, H = row["image_wh"]
    w, h = x1 - x0, y1 - y0
    score = row["score"]
    out = np.zeros(N_FEATURES, dtype=np.float64)
    out[:12] = (
        (x0 + x1) / (2 * W),
        (y0 + y1) / (2 * H),
        w / W,
        h / H,
        w / h,
        math.log(w),
        math.log(h),
        x0 / w,
        y0 / h,
        (W - x1) / w,
        (H - y1) / h,
        score,
    )
    raw = row["candidates"]
    n = len(raw)
    if not n:
        return out
    mat = np.asarray(raw, dtype=np.float64)
    if mat.shape != (n, 5):
        raise ValueError("Expected N x 5 candidates")
    dx = (mat[:, :4] - row["baseline"]) / (-w, -h, w, h)
    q = mat[:, 4].copy()
    mu = q.sum() / n
    out[12:20] = (
        n,
        q.min(),
        mu,
        q.max(),
        math.sqrt(max(0.0, (q @ q) / n - mu * mu)),
        np.count_nonzero(q < 0.1) / n,
        np.count_nonzero(q < 0.25) / n,
        np.count_nonzero(q < 0.5 * score) / n,
    )

    # Nearest-rank quartiles, nonnegative outer-tail gaps and support.
    z = np.sort(dx, axis=0)
    avg = dx.sum(axis=0) / n
    out[20:24] = avg
    out[24:28] = np.sqrt(np.maximum(0.0, (dx * dx).sum(axis=0) / n - avg * avg))
    out[28:32] = z[(n - 1) // 2]
    out[32:36] = z[(3 * n - 1) // 4] - z[(n - 1) // 4]
    M = np.maximum(z[-1], 0.0)
    out[36:40] = M - np.maximum(z[(9 * n - 1) // 10], 0.0)
    out[40:44] = M - np.maximum(z[-2], 0.0) if n > 1 else M
    out[44:48] = (dx > 0).sum(axis=0) / n
    out[48:52] = M

    # Preserve every box and the confidence multiset. Only the score-box
    # association changes. Candidates can be in arbitrary input order.
    seed = zlib.crc32(str(row["id"]).encode("utf-8"), 20261226)
    qs = np.empty((2, n))
    qs[0] = q
    qs[1] = np.random.Generator(np.random.PCG64(seed)).permutation(q)
    # Each block: signed weighted mean then three thresholded frontiers.
    paths = out[52:].reshape(2, 4, 4)
    paths[:, 0, :] = (qs @ dx) / max(1.0e-15, mu * n)
    keep = qs[:, None, :] >= np.array([0.10, 0.25, 0.75 * score])[:, None]
    paths[:, 1:, :] = np.maximum(0.0, (keep[:, :, :, None] * dx).max(axis=2))
    return out
