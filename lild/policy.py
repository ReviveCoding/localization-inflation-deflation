"""Fit decision heads and call the C++ box search.

Offsets are signed fractions of the detector box width or height in
left, top, right, bottom order.
"""

import ctypes as ct
import numpy as np
import sys, os, subprocess, shutil, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "policy.cpp"
LIB = ROOT / (
    "ldpol12_"
    + hashlib.sha256(SRC.read_bytes()).hexdigest()[:12]
    + (".dll" if os.name == "nt" else ".so")
)
_lib = None


def build():
    if LIB.is_file():
        return str(LIB)
    f = LIB.with_name("tmp_" + str(os.getpid()) + LIB.suffix)
    if os.name == "nt" and shutil.which("cl"):
        cmd = [
            "cl",
            "/nologo",
            "/O2",
            "/fp:fast",
            "/arch:AVX2",
            "/std:c++17",
            "/EHsc",
            "/openmp",
            "/LD",
            "policy.cpp",
            "/Fe:" + f.name,
        ]
    else:
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-ffast-math",
            "-fopenmp",
            "-shared",
            "-o",
            f.name,
            "policy.cpp",
        ]
        if os.name != "nt":
            cmd.insert(1, "-fPIC")
    subprocess.run(cmd, check=True, cwd=ROOT, stdout=sys.stderr)
    if LIB.exists():
        f.unlink()
    else:
        os.replace(f, LIB)
    return str(LIB)


def _load():
    global _lib
    if _lib is None:
        _lib = ct.CDLL(build())
        _lib.ld_run.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 8
        _lib.ld_run.restype = None
    return _lib


def _full(a, n, *dims):
    a = np.ascontiguousarray(a, dtype="d")
    if a.shape != (n, *dims) or not np.isfinite(a).all():
        raise ValueError(f"Expected a finite array of shape {(n, *dims)}, got {a.shape}")
    return a


def _rho(x, w):
    return np.maximum(x @ w[0] + w[1], 0)


def _forward(x, model):
    if model is None:
        return None
    x = (x - model[0]) / model[1]
    x = _rho(x, model[2:4])
    x = _rho(x, model[4:6])
    return x @ model[6] + model[7]


def _features(Y, Q, V, U, H, C):
    n = len(Y)
    x = np.minimum(Y, 0)
    a = ((1 + x[:, :, :2] + x[:, :, 2:]).clip(0)).prod(-1)
    v = np.asarray(H.get("disagree", np.zeros((n, 4)))).reshape(n, 4)
    return np.column_stack(
        (Q, V, U, v, Y.mean(1), Y.std(1), np.quantile(a, [0.1, 0.5, 0.9], axis=1).T)
    )


def predict(
    draws, caps, gate, quality, small, unc, candidates, heads, knobs=None, return_options=False
):
    """Score the ten LD policies and ten controls for each search region."""
    H = heads if heads is not None else {}
    n, S, _ = draws.shape
    if caps.ndim == 2:
        caps = caps[:, None, :]
    k = caps.shape[1]
    Y = _full(draws, n, S, 4)
    A = _full(caps, n, k, 4)
    C = _full(candidates, n, 32, 5)
    if not (1 <= S <= 512 and np.min(A) >= -1e-8 and np.all(1 + Y[:, :, :2] + Y[:, :, 2:] > 0)):
        raise ValueError("Check the number of draws, box dimensions and search limits")
    Q, V, U, G = (_full(d, n, 4) for d in (quality, small, unc, gate))
    if not all(np.all((d >= -1e-7) & (d <= 1 + 1.0e-7)) for d in (Q, V, U)):
        raise ValueError("Quality, size and uncertainty weights must be in [0, 1]")
    if A.min() < 0:
        A = np.maximum(0, A)
    F = np.zeros((n, 202), dtype="d")
    F[:, :4] = _full(H.get("frame", np.full((n, 4), 1.0e6)), n, 4)
    F[:, 4:20] = np.column_stack((G, Q, V, U))
    F[:, 20:24] = _full(H.get("signed", G), n, 4)
    F[:, 24:28] = _full(H.get("residual", Y.mean(1)), n, 4)
    F[:, 28:36] = _full(H.get("peaks", np.stack((G, G), axis=1)), n, 2, 4).reshape(n, 8)
    F[:, 36:52] = _full(
        H.get("medians", np.broadcast_to(G[:, None, :], (n, 4, 4))), n, 4, 4
    ).reshape(n, 16)
    F[:, 52:76] = 1.0 / 6.0
    model = H.get("learned", {})
    if model:
        x = _features(Y, Q, V, U, H, C).astype("f")
        for name, sl in [("gain", slice(76, 160)), ("joint", slice(160, 202))]:
            w = _forward(x, model.get(name))
            if w is not None:
                F[:, sl] = w
        direct = _forward(x, model.get("direct"))
        if direct is not None:
            if "signed" not in H:
                F[:, 20:24] = direct[:, :4]
            if "residual" not in H:
                F[:, 24:28] = direct[:, 4:]
        mix = _forward(x, model.get("mix"))
        if mix is not None:
            mix = mix.reshape(n, 4, 6)
            p = np.exp(mix - mix.max(2, keepdims=True))
            F[:, 52:76] = (p / p.sum(2, keepdims=True)).reshape(n, 24)
    if not np.isfinite(F).all():
        raise ValueError("The decision head returned a nonfinite value")
    defaults = dict(
        eta=0.005,
        beta=0.0025,
        gamma=0.1,
        alpha=0.05,
        tail=0.25,
        xi=0.0001,
        best=1,
        theta=0,
        neutral=0,
    )
    knobs = knobs or {}
    K = np.array([knobs.get(k, v) for k, v in defaults.items()], dtype="d")
    if not (
        np.isfinite(K).all()
        and 0 < K[3] < 1
        and 0 <= K[4] <= 1
        and 1 <= K[6] <= 4
        and 0 <= K[7] < 24
        and 0 <= K[8] < 16
    ):
        raise ValueError("Invalid policy parameters")
    out = np.empty((n, k, 20, 4), dtype="d")
    opt = np.empty((n, k, 24, 4), dtype="d") if return_options else None
    exp = np.empty((n, 4, 4), dtype="d") if return_options else None
    threads = max(1, int(os.getenv("LD12_THREADS", "1")))
    _load().ld_run(
        n,
        k,
        S,
        threads,
        *(x.ctypes.data if x is not None else None for x in (Y, A, C, F, K, out, opt, exp)),
    )
    if not (
        np.isfinite(out).all()
        and (out >= -0.49 - 1.0e-12).all()
        and (out <= A[:, :, None, :] + 1.0e-12).all()
    ):
        raise ValueError("The solver returned a nonfinite or out-of-bounds offset")
    if return_options:
        return out, opt, exp
    return out


def _gains(Y, y, d):
    def area(x):
        return (1 + x[..., 0] + x[..., 2]) * (1 + x[..., 1] + x[..., 3])

    def score(x, z):
        a = area(x)
        g = area(z)
        a0, b0, c0, e0 = [np.minimum(x[..., j], z[..., j]) for j in range(4)]
        t = np.maximum(0, 1 + a0 + c0) * np.maximum(0, 1 + b0 + e0)
        return np.stack([t / g, t / a, t / (a + g - t)], -1)

    chunks = []
    for j in range(0, len(Y), 128):
        v = slice(j, j + 128)
        a = d[v]
        z = Y[v]
        b = score(np.zeros(4), z).mean(1)
        r = score(a[:, :, None, :], z[:, None, :, :]).mean(2)
        pred = r - b[:, None]
        true = score(a, y[v, None]) - score(np.zeros(4), y[v])[:, None]
        delta = area(a) - 1
        ov = (1 + delta) * r[..., 1] - b[:, None, 1]
        f = np.concatenate([a, abs(a), np.stack([delta, ov, delta - ov], 2), pred], 2)
        chunks.append((f, true - pred))
    return tuple(np.concatenate(v) for v in zip(*chunks))


def _train(x, y, targets, typ, seed):
    """Fit a two-layer head with zero predicted gain for a zero displacement."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    T = lambda x: torch.tensor(x, dtype=torch.float32, device="cpu")
    rng = np.random.default_rng(seed)
    m = x.mean(0)
    s = x.std(0).clip(0.002)
    X = T((x - m) / s)
    out = dict(gain=84, joint=42, mix=24, direct=8)[typ]
    M = nn.Sequential(
        nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, out)
    )
    M[-1].weight.data.mul_(0.05)
    M[-1].bias.data.zero_()
    opt = torch.optim.AdamW(M.parameters(), lr=0.002, weight_decay=0.01)
    Y = T(y)
    if typ in ("gain", "joint"):
        features, b = T(targets[0]), T(targets[1])
    elif typ == "mix":
        E = T(targets)

        def area(d):
            return (1 + d[:, 0] + d[:, 2]) * (1 + d[:, 1] + d[:, 3])

    for ep in range(7):
        for i in np.array_split(rng.permutation(len(y)), 1 + len(y) // 128):
            z = M(X[i])
            if typ in ("gain", "joint"):
                h = torch.bmm(features[i], z.reshape(len(i), -1, 14).transpose(1, 2))
                loss = ((h[:, :, :3] - b[i]) ** 2).mean() * 100
                if typ == "gain":
                    loss = loss + 0.5 * ((h[:, :, 3:] - b[i].abs()) ** 2).mean() * 100
                loss = loss + 0.04 * (z * z).mean()
            elif typ == "mix":
                d = (z.reshape(-1, 4, 6).softmax(2) * E[i]).sum(2)
                g = Y[i]
                v = torch.minimum(g, d)
                ov = (1 + v[:, :2] + v[:, 2:]).relu().prod(1)
                loss = (1 - ov / (area(g) + area(d) - ov)).mean() + F.smooth_l1_loss(
                    d, g, beta=0.01
                )
            else:
                loss = F.smooth_l1_loss(z[:, :4], Y[i], beta=0.01) + 5 * F.mse_loss(z[:, 4:], Y[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0)
            opt.step()
    ret = [m, s]
    for layer in M[::2]:
        ret.extend([layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy()])
    return ret


def fit(draws, caps, gate, quality, small, unc, candidates, heads, y, seed=1501, groups=None):
    """Fit the decision heads from out-of-fold training predictions.

    Use one reference region per object. Gain estimation, expert mixing and
    joint selection use separate groups of drives, image authors or frames.
    """
    Y = np.asarray(draws, dtype="d")
    n = len(Y)
    y = _full(y, n, 4)
    C = np.asarray(candidates)
    H = {k: v for k, v in heads.items() if k != "learned"}
    A = caps if caps.ndim == 2 else caps[:, 0]
    if groups is None:
        groups = np.arange(n)
    groups = np.asarray(groups)
    order = np.random.default_rng(seed).permutation(np.unique(groups))
    if len(order) < 3:
        raise ValueError("At least three groups are required for gain, mixture and joint fitting")
    j = max(1, int(0.5 * len(order)))
    k = max(1, int(0.25 * len(order)))
    first, second, last = [
        np.flatnonzero(np.isin(groups, u)) for u in (order[:j], order[j : j + k], order[j + k :])
    ]
    x = _features(Y, quality, small, unc, H, C).astype("f")
    learned = {}

    def train_set(ix):
        h = {
            k: np.asarray(v)[ix]
            for k, v in H.items()
            if k in ("frame", "signed", "residual", "medians", "peaks", "disagree")
        }
        h["learned"] = learned
        d, op, e = predict(
            Y[ix], A[ix], gate[ix], quality[ix], small[ix], unc[ix], C[ix], h, return_options=True
        )
        E = np.concatenate([np.zeros((len(ix), 1, 4)), e, gate[ix, None]], 1)
        return d[:, 0], E

    d, E = train_set(first)
    rng = np.random.default_rng(1501 + seed)
    rand = E[
        np.arange(len(E))[:, None, None],
        rng.integers(0, 5, (len(E), 10, 4)),
        np.arange(4)[None, None],
    ]
    d0 = np.concatenate([d[:, [0, 3, 4]], E, rand], 1)
    d0 = np.minimum(A[first, None], np.maximum(d0, -0.49))
    f = _gains(Y[first], y[first], d0)
    learned["gain"] = _train(x[first], y[first], f, "gain", seed)
    if "signed" not in H or "residual" not in H:
        learned["direct"] = _train(x[first], y[first], None, "direct", seed + 1)
    d, E = train_set(second)
    learned["mix"] = _train(x[second], y[second], E.transpose(0, 2, 1), "mix", seed + 2)
    d, E = train_set(last)
    d1 = np.concatenate(
        [d[:, :9], np.minimum(A[last, None], np.maximum(gate[last, None], -0.49))], 1
    )
    f = _gains(Y[last], y[last], d1)
    learned["joint"] = _train(x[last], y[last], f, "joint", seed + 3)
    return learned
