"""Independent NumPy reference checks for the LD 1.2 policy search.
Run after policy.build(), without datasets or network checkpoints.
"""

from itertools import product
import numpy as np
from lild import policy


def scale_menu(Y, a):
    area = (1 + Y[:, :2] + Y[:, 2:]).prod(1)
    rho = np.r_[0.0, np.quantile(np.log(area), [0.10, 0.25, 0.50, 0.75, 0.90])]
    c = np.quantile(0.5 * (Y[:, 2:] - Y[:, :2]), [0.25, 0.5, 0.75], axis=0)
    for u, r in product(rho, np.arange(-4, 5) * 0.05):
        wh = np.exp([0.5 * u + r, 0.5 * u - r])
        v = (wh - 1) * 0.5
        l = np.maximum(v - a[:2], -0.49 - v)
        h = np.minimum(v + 0.49, a[2:] - v)
        if (h < l).any():
            continue
        t = np.vstack([[0.0, 0.0], l, h, c]).clip(l, h)
        for t0 in product(*[np.unique(k) for k in t.T]):
            yield np.r_[v - t0, v + t0], u, r, t0


def check(y, a, e, d, q, v, u, opts):
    def area(x):
        return (1 + x[..., :2] + x[..., 2:]).prod(-1)

    def score(d):
        z = np.minimum(d[:, None, :], y[None, :, :])
        hit = (1 + z[..., :2] + z[..., 2:]).clip(0).prod(-1)
        return np.stack(
            (hit / area(y), hit / area(d)[:, None], hit / (area(d)[:, None] + area(y) - hit)), -1
        )

    base = score(np.zeros((1, 4)))

    def gains(x):
        return score(x) - base

    def weight(x):
        return gains(x).mean((1, 2)) - 0.005 * (abs(x) * (q + u + v)).sum(1)

    e = np.vstack([e * 0, e])
    signs = np.array(list(product(*[np.unique(z) for z in e.T])))
    positive = signs.clip(-0.49, a)
    both = np.vstack([signs, -signs]).clip(-0.49, a)

    def test(id, cands, f=weight):
        scores = f(cands)
        assert np.min(np.linalg.norm(cands - d[id], axis=1)) < 1.0e-11
        assert abs(f(d[id : id + 1])[0] - scores.max()) < 1.0e-10, (
            id,
            scores.max(),
            f(d[id : id + 1]),
        )

    test(0, positive)
    test(1, both)
    test(11, e.clip(-0.49, a))
    poss = np.vstack([e, np.quantile(y, [0.2, 0.4, 0.6, 0.8], axis=0)]).clip(-0.49, a)
    occ = np.array(list(product(*[np.unique(z) for z in poss.T])))
    rp = gains(occ).mean(1)[:, :2]
    g = np.array([[z, 1 - z] for z in np.arange(5) * 0.25])
    top = np.argsort(rp @ g.T, axis=0)[-16:].ravel()
    test(2, np.vstack([occ[top], np.zeros(4)]))
    boxes, rho, r, ts = map(np.array, zip(*scale_menu(y, a)))
    shape = rho == 0
    test(3, boxes[shape])
    test(16, boxes[shape & (r == 0)])
    test(17, boxes[shape & np.all(ts == 0, axis=1)])
    test(4, boxes, lambda d: weight(d) - 0.0025 * (q + v).mean() * np.abs(np.log(area(d))))
    menu = np.vstack([positive, boxes])
    test(18, menu, lambda d: gains(d).mean(1).min(1))

    def robust(x):
        z = gains(x).mean(2)
        m = 0.05 * z.shape[1]
        tail = (np.sort(z, axis=1) * np.clip(m - np.arange(z.shape[1]), 0, 1)).sum(1) / m
        return weight(x) + 0.25 * (tail - z.mean(1))

    test(6, menu, robust)
    assert weight(d[8:9])[0] >= -1.0e-11
    assert np.max(abs(d[9] - opts[0])) < 1.0e-12
    assert np.max(abs(d[19] - opts[0])) < 1.0e-12


def test_policy(n=16):
    rng = np.random.default_rng(20261227)
    frame = rng.uniform(0, 1, (n, 4))
    frame[0] = 0
    y = rng.normal(0.01, 0.065, (n, 128, 4)).clip(-0.49, frame[:, None])
    y[1, :, 0] = np.linspace(-0.70, 0.1, len(y[1]))
    y[1, :, 2] = np.maximum(y[1, :, 2], -0.2)
    A = rng.uniform(0.001, 0.45, (n, 66, 4)).clip(0, frame[:, None])
    A[:, 0] = 0.0
    C = rng.normal(0, 0.05, (n, 32, 5))
    C[:, :, 4] = rng.uniform(0.01, 0.8, (n, 32))
    C[0] = 0
    x = np.median(y, axis=1)
    q, v, u = rng.uniform(0, 1, (3, n, 4))
    args = (x, q, v, u, C, {"frame": frame})
    d, o, e = policy.predict(y, A, *args, return_options=True)
    proj = policy.predict(y, A[:, ::-1], *args)[:, ::-1]
    np.testing.assert_allclose(d, proj, atol=1e-10, rtol=0)
    assert np.all(d[:, 0] <= 1e-12)
    area = (1 + d[:, :, :, :2] + d[:, :, :, 2:]).prod(-1)
    np.testing.assert_allclose(area[:, :, [3, 16, 17]], 1.0, atol=1.0e-11, rtol=0.0)
    for i in range(n):
        check(y[i], A[i, i % 66], e[i], d[i, i % 66], q[i], v[i], u[i], o[i, i % 66])
    print(f"Verified 20 decisions per search region across 66 regions for each of {n} objects.")


if __name__ == "__main__":
    test_policy()
