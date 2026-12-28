"""Policy features and target-domain transport from the experiment runner.

The caller supplies the tensors. There is no checkpoint or dataset lookup.
"""

import numpy as np


def codes(q, ix):
    a = np.prod(q.X[ix, 2:4], axis=1)
    return np.searchsorted([0.01, 0.1225], a, side="right") + 3 * (q.L[ix].min(1) < 0.03)


def center(d):
    return np.concatenate(
        [0.5 * (d[..., 2:] - d[..., :2]), np.log(1 + d[..., 2:] + d[..., :2])], axis=-1
    )


def estimate(q, ix, Y):
    X = center(Y)
    dev = X - X.mean(1, keepdims=True)
    var = dev.transpose(0, 2, 1) @ dev / (X.shape[1] - 1)
    e = center(q.y[ix]) - X.mean(1)
    mean = e.mean(0)
    T = np.cov(e.T)
    S = var.mean(0)
    code = codes(q, ix)
    P = []
    counts = []
    for j in range(6):
        m = code == j
        n = len(np.unique(q.group[ix[m]]))
        counts.append(n)
        r = n / (n + 60.0) if n >= 2 else 0.0
        Z = 1.0e-5 * np.eye(4)
        bias = mean
        ct, cs = T, S
        if r:
            bias = (1 - r) * mean + r * e[m].mean(0)
            ct = (1 - r) * T + r * np.cov(e[m].T)
            cs = (1 - r) * S + r * var[m].mean(0)
        P.append(
            np.vstack(
                [bias, np.linalg.cholesky(ct + Z) @ np.linalg.inv(np.linalg.cholesky(cs + Z))]
            )
        )
    return np.stack(P)


def transfer(q, ix, y, p):
    X = center(y)
    mu = X.mean(1, keepdims=True)
    theta = p[codes(q, ix)]
    z = mu + theta[:, :1] + (X - mu) @ theta[:, 1:].transpose(0, 2, 1)
    r = 0.5 * np.expm1(z[..., 2:].clip(-5, 5))
    d = np.minimum(np.concatenate([r - z[..., :2], r + z[..., :2]], -1), q.L[ix, None])
    bad = (1 + d[..., :2] + d[..., 2:] <= 0).any(2)
    d[bad] = y[bad]
    return d


def inputs(q, ix, t, Y, h, learned=None):
    L = q.L[ix]
    wh = q.b[ix, 2:] - q.b[ix, :2]
    frame = wh * (1 + L[:, :2] + L[:, 2:])
    s = 0.01 + 0.025 * (1 - q.X[ix, 11:12]) + 1.5 / np.tile(wh, 2)
    size = np.tile(wh * 640 / frame.max(1, keepdims=True), 2)
    v = np.clip((40 - size) / 30, 0, 1)
    a = np.sort(Y, axis=1)
    u = np.clip((0.25 * (a[:, 96] - a[:, 32]) + h["expert_dispersion"]) / s, 0, 1)
    Q = (abs(Y) <= 0.01).mean(1)
    lam = np.minimum(0.2, 0.025 * v + 0.045 * Q + 0.025 * u)
    tau = 0.55 - 0.05 * np.maximum(v, Q)

    def quant(p):
        return np.take_along_axis(a, np.ceil(128 * p[:, None]).astype(int) - 1, 1)[:, 0]

    g = np.where(
        (Y <= 0).mean(1) < tau - lam,
        quant(tau - lam),
        np.where((Y < 0).mean(1) > tau + lam, quant(tau + lam), 0.0),
    )
    C = q.C[ix] if t == 4 else np.zeros((len(ix), 32, 5))
    cw = C[:, :, 4:5]
    ca = (C[:, :, :4] * cw).sum(1) / cw.sum(1).clip(1.0e-8)
    heads = dict(
        frame=L,
        peaks=h["peaks"],
        medians=h.get("medians", a[:, [45, 63, 70, 82]]),
        disagree=np.where(cw.sum(1) > 0, abs(ca - a[:, 63]), 0.0),
    )
    if learned is not None:
        heads["learned"] = learned
    return g, Q, v, u, C, heads
