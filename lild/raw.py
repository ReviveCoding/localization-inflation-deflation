"""Exact LI Raw direction on an empirical distribution of 100 scenarios."""

import numpy as np

_POPCOUNT = np.array([bin(i).count("1") for i in range(1 << 10)], dtype=np.uint8)


def _joint(draws, allowed=5):
    """Exact batch equivalent of min_area_joint on 100 in-frame draws.

    The six largest order statistics per side suffice. At most five rows
    per side can violate its smallest trial threshold. Assign one bit per
    row in the union of those exceptions, at most 20. The popcount of the
    union across a trial's four sides is its exact joint miss count.
    """
    ranks = np.sort(draws, axis=1)[:, -(allowed + 1) :, :]
    exceptional = (draws > ranks[:, :1, :]).any(axis=2)
    pos = exceptional.cumsum(axis=1, dtype=np.uint32)
    bits = np.left_shift(np.uint32(1), np.maximum(pos, 1) - np.uint32(1))
    bits[~exceptional] = 0
    misses = draws[:, :, None, :] > ranks[:, None, :, :]
    mask = np.sum(misses * bits[:, :, None, None], axis=1, dtype=np.uint32)
    left, top, right, bottom = (
        mask[:, :, 0, None, None, None],
        mask[:, None, :, 1, None, None],
        mask[:, None, None, :, 2, None],
        mask[:, None, None, None, :, 3],
    )
    union = left | top | right | bottom
    if hasattr(np, "bitwise_count"):
        bad = np.bitwise_count(union) > allowed
    else:
        bad = (_POPCOUNT[union & 1023] + _POPCOUNT[union >> 10]) > allowed
    x = ranks[:, :, 0, None, None, None] + ranks[:, None, None, :, 2, None]
    y = ranks[:, None, :, 1, None, None] + ranks[:, None, None, None, :, 3]
    area = x + y + x * y
    area[bad] = np.inf
    # C-order traversal is lexicographic L,T,R,B order, even with ties.
    best = area.reshape(len(draws), -1).argmin(axis=1)
    coord = np.stack(np.unravel_index(best, (allowed + 1,) * 4), axis=1)
    return ranks[np.arange(len(ranks))[:, None], coord, np.arange(4)]


def raw_direction(scenarios, frame):
    """Minimum area for 95 jointly covered draws, before any level calibration.

    scenarios is (N,100,4). Each row contains nonnegative outward distances
    in anchor units. frame is the (N,4) distance to image boundaries.
    """
    y = np.asarray(scenarios, dtype=np.float64)
    limits = np.asarray(frame, dtype=np.float64)
    if y.ndim != 3 or y.shape[1:] != (100, 4) or len(y) == 0:
        raise ValueError("Expected a nonempty (N,100,4) sample")
    if limits.shape != (len(y), 4) or not np.isfinite(limits).all():
        raise ValueError("Expected finite (N,4) frame distances")
    if not np.isfinite(y).all() or (y < 0).any() or (y > limits[:, None]).any():
        raise ValueError("Draws must fall between the anchor and the frame")
    return np.concatenate([_joint(y[i : i + 160]) for i in range(0, len(y), 160)])
