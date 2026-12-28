"""LI 1.5, ltrb outward distances in anchor units. No evaluation labels at inference.

Calibrate on BDD only. Histograms keep joint event frequencies and GT scaling.
Beyond the .5 core, exceedance events are disjoint on IoU >= .5 matches.
A second, group-disjoint calibration part selects risk prices and evaluates
feasibility. No policy adapts to a test batch's composition or identifiers.
"""

import numpy as np

NAMES = [
    "Consensus",
    "ConsensusRepair",
    "ConsensusReallocation",
    "AdaptiveReallocation",
    "RiskReallocation",
    "RecallReallocation",
    "DualRisk",
    "RobustReallocation",
    "CandidateReallocation",
    "ConstrainedJoint",
]
TARGETS = {1: (0.90, 0.99), 2: (0.95, 0.995), 3: (0.97, 0.997), 4: (0.99, 0.999)}
_GRID = 0.5 + np.arange(21) / 40.0


def _area(d):
    return (1 + d[..., 0] + d[..., 2]) * (1 + d[..., 1] + d[..., 3]) - 1


def _risk_features(x, b, c, t, k):
    # Common inputs describe uncertainty inside the two rank policies and CJ.
    # Candidate model adds confidence/geometry, frontier and support statistics.
    u = c - b
    n = x[:, 12:13]
    w = x[:, 52:56]
    spread = x[:, 24:28]
    return [
        u,
        ((t > b).astype(float) + (k > b)),
        x[:, 11:12] + np.zeros_like(b),
        x[:, 5:7].repeat(2, axis=0).reshape(len(x), 4),
        w,
        spread,
        x[:, 44:48],
        x[:, 48:52],
        x[:, 40:44],
        (w - x[:, 20:24]) * n / (n + 4),
        (c - x[:, 48:52]) / (spread + 0.05),
    ]


def _inputs(x, L, r):
    b = np.minimum(L, 0.5)
    c = np.maximum(b, np.minimum(L, r["CompetitiveJoint"]))
    t = np.asarray(r["TreeRank"])
    k = np.asarray(r["LIrank"])
    return b, c, t, k


def _learn(x, y, L, r):
    b, c, t, k = _inputs(x, L, r)
    # Side-specific P(Y>t), E[(Y-t)+ / relative GT extent]. Never regress
    # signed offsets against an already clipped target.
    z = np.maximum(y[..., None] - _GRID, 0)
    den = 1 + y[:, :2] + y[:, 2:]
    if not (den > 0).all():
        raise ValueError("invalid ground truth")
    values = np.concatenate([(z > 0).astype(float), z / np.tile(den, 2)[..., None]], axis=2)
    # Weak smoothing prior prevents degeneracy if no tail was observed.
    prior = 0.001 * np.maximum(0, 1 - 2 * (_GRID - 0.5)) ** 3
    base = (values.sum(0) + 64 * np.r_[prior, 0.065 * prior]) / (len(x) + 64)
    tables = []
    for f in _risk_features(x, b, c, t, k):
        cuts = np.quantile(f, [0.2, 0.4, 0.6, 0.8], axis=0).T
        ix = (f[:, :, None] > cuts).sum(2)
        p = np.empty((4, 5, 42))
        for j in range(4):
            for h in range(5):
                rows = values[ix[:, j] == h, j]
                p[j, h] = (rows.sum(0) + 384 * base[j]) / (len(rows) + 384)
        tables.append((cuts, p))
    return tables


def _curves(tables, x, b, c, t, k):
    # Convex pool plus a conservative worst-bin envelope. Avoid allocating
    # (N,features,4,42) on the host.
    full = np.zeros((len(x), 4, 42))
    upper = np.zeros_like(full)
    for i, (f, (cuts, p)) in enumerate(zip(_risk_features(x, b, c, t, k), tables)):
        v = p[np.arange(4), (f[:, :, None] > cuts).sum(2)]
        full += v
        if i == 3:
            plain = full / 4.0
        np.maximum(upper, v, out=upper)
    full /= len(tables)
    return plain, full, 0.65 * full + 0.35 * upper


def _take(curves, d, L):
    # Linearly interpolate adjacent .025 survival knots. A clipped image
    # boundary has no unobserved area beyond it.
    q = np.clip(40 * (d - 0.5), 0, 20)
    i = np.minimum(q.astype(int), 19)
    rows = np.arange(len(d))[:, None]

    def get(off):
        f = curves[rows, np.arange(4), i + off]
        h = curves[rows, np.arange(4), i + off + 1]
        return np.where(d >= L, 0, f + (q - i) * (h - f))

    return get(0), get(21)


def _adaptive(p, v, b, t, k):
    # Exact quadratic inverse along a monotone shrink path. Use per-object
    # budgets, so inference never knows the mean on the matched evaluation set.
    ref = np.minimum(_area(t), _area(k))
    goal = np.maximum(_area(b), ref - 0.01)
    need = np.maximum(0, _area(p) - goal)
    x = v[:, 0] + v[:, 2]
    y = v[:, 1] + v[:, 3]
    P = x * (1 + p[:, 1] + p[:, 3]) + y * (1 + p[:, 0] + p[:, 2])
    Q = x * y
    root = 2 * need / np.maximum(1e-15, P + np.sqrt(np.maximum(0, P * P - 4 * Q * need)))
    lam = np.where(need > P - Q, 1.0, np.clip(root, 0, 1))
    return p - lam[:, None] * v


def _common(x, L, r, tables):
    b, c, t, k = _inputs(x, L, r)
    none = np.maximum(t, k) <= b
    both = np.minimum(t, k) > b
    v = none * (c - b)
    p = np.where(both & (c - b <= 0.05 + 1e-10), np.maximum(c, np.minimum(L, b + 0.125)), c)
    out = dict(zip(NAMES[:4], [c - 0.5 * v, p, p - 0.5 * v, _adaptive(p, v, b, t, k)]))
    plain, full, robust = _curves(tables, x, b, c, t, k)
    return out, (b, c, t, k, p, plain, full, robust)


def _paths(ctx, L):
    b, c, t, k, p, plain, full, robust = ctx
    none = np.maximum(t, k) <= b
    both = np.minimum(t, k) > b
    # Marginal cost is height for horizontal changes and width for vertical.
    price = np.tile(1 + c[:, :2][:, ::-1] + c[:, 2:][:, ::-1], 2)
    lo = b + 0.25 * (c - b)
    hi = np.minimum(L, np.maximum(p, c + 0.125))
    for curve, indices in ((plain, (0, 1, 2)), (robust, (3,)), (full, (4,))):
        fl, rl = _take(curve, lo, L)
        fc, rc = _take(curve, c, L)
        fh, rh = _take(curve, hi, L)
        for i in indices:
            # Units of the dual criterion are FCR + 14 RR. Robust mode
            # assesses cut with pessimistic risks, gain with shrunken risks.
            wf, wr = [(1, 0), (0, 14), (1, 14), (1, 20), (1, 14)][i]
            loss = (wf * (fl - fc) + wr * (rl - rc)) / np.maximum((c - lo) * price, 1e-12)
            gain = (wf * (fc - fh) + wr * (rc - rh)) / np.maximum((hi - c) * price, 1e-12)
            if i == 3:
                gain *= 0.7
            # The price is a smoothing scale, not a target area fraction.
            floor = 0.003
            trim = (c - lo) * np.where(none, 1, np.where(both, 0, 0.30)) * floor / (floor + loss)
            add = (hi - c) * np.where(both, 1, np.where(none, 0, 0.45)) * gain / (floor + gain)
            yield NAMES[i + 4], p - np.minimum(p - c, add) + add, trim


def _joint(ctx, L, price):
    # Minimize area + price*(miss + 14*missed fraction) exactly over a
    # 2^4 menu, augmented by CJ, the core, the two ranks and repair.
    b, c, t, k, p, _, f, _ = ctx
    lo = b + 0.5 * (c - b)
    hi = np.minimum(L, np.maximum(p, c + 0.1))

    def loss(d):
        s, z = _take(f, d, L)
        return s + 14 * z

    a = loss(lo)
    h = loss(hi)
    best = c.copy()
    score = _area(c) + price * loss(c).sum(1)

    def update(d, ell):
        val = _area(d) + price * ell
        ok = val < score
        best[ok] = d[ok]
        score[ok] = val[ok]

    for d in (b, t, k, p):
        update(d, loss(d).sum(1))
    # Optimize vertical directions by their exact best responses to width.
    for left in (0, 1):
        for right in (0, 1):
            d = lo.copy()
            ell = a.copy()
            for j, up in ((0, left), (2, right)):
                if up:
                    d[:, j] = hi[:, j]
                    ell[:, j] = h[:, j]
            W = 1 + d[:, 0] + d[:, 2]
            for j in (1, 3):
                up = price * (a[:, j] - h[:, j]) > W * (hi[:, j] - lo[:, j])
                d[up, j] = hi[up, j]
                ell[up, j] = h[up, j]
            update(d, ell.sum(1))
    return best


def _score(d, Y):
    gt = 1 + Y[:, :2] + Y[:, 2:]
    inside = 1 + np.minimum(d[:, :2], Y[:, :2]) + np.minimum(d[:, 2:], Y[:, 2:])
    return np.array([(Y <= d).all(1).mean(), (inside / gt).prod(1).mean(), _area(d).mean()])


def _fit_level(tables, x, y, L, r, level):
    _, ctx = _common(x, L, r, tables)
    b, c, t, k, p = ctx[:5]
    cu = _score(c, y)
    ref = min(_area(t).mean(), _area(k).mean())
    target = np.maximum(TARGETS[level], cu[:2])
    result = dict(tables=tables, params={}, audit={}, target=target.tolist(), rank_area=float(ref))

    def choose(name, menu):
        trials = []
        for value, d in menu:
            f, rec, cost = _score(d, y)
            feasible = f >= target[0] - 1e-14 and rec >= target[1] - 1e-14 and cost < ref
            # Lexicographic empirical constraints; explicitly record infeasibility.
            debt = max(0, target[0] - f) + 14 * max(0, target[1] - rec)
            trials.append(
                (
                    (not feasible, debt if not feasible else 0, cost),
                    value,
                    dict(FCR=float(f), RR=float(rec), area=float(cost), feasible=bool(feasible)),
                )
            )
        _, value, stat = min(trials, key=lambda z: z[0])
        result["params"][name] = value
        result["audit"][name] = stat

    for name, repair, trim in _paths(ctx, L):
        choose(name, ((v, repair - v * trim) for v in (1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0)))
    choose(
        NAMES[-1],
        (
            (w, _joint(ctx, L, w))
            for w in (8.0, 35.0, 100.0, 225.0, 450.0, 900.0, 1800.0, 3600.0, 7200.0)
        ),
    )
    return result


def fit(X, Y, L, raw, groups=None):
    """Use only the calibration partition provided by the caller."""
    X, Y, L = map(np.asarray, (X, Y, L))
    if len(X) < 2:
        raise ValueError("need separate estimation and price data")
    unit = (
        np.arange(len(X))
        if groups is None
        else np.unique(groups, return_inverse=True)[1].reshape(-1)
    )
    G = int(unit.max() + 1)
    if G < 2:
        raise ValueError("need >=2 calibration groups")
    fit_ids = np.random.default_rng(15071).permutation(G)[: max(1, int(0.64 * G))]
    train = np.isin(unit, fit_ids)
    res = {
        "n_hist": int(train.sum()),
        "n_choose": int((~train).sum()),
        "group_split": groups is not None,
    }
    for level in TARGETS:

        def subset(mask):
            return {m: raw[level][m][mask] for m in ("CompetitiveJoint", "TreeRank", "LIrank")}

        tables = _learn(X[train], Y[train], L[train], subset(train))
        res[level] = _fit_level(tables, X[~train], Y[~train], L[~train], subset(~train), level)
    return res


def predict(model, X, L, raw, level):
    """Pure array transform; no label access or test-batch optimization."""
    X, L = np.asarray(X), np.asarray(L)
    if X.shape[1] < 68 or L.shape != (len(X), 4) or np.any(L < 0):
        raise ValueError("invalid input")
    state = model[level]
    params = state["params"]
    out = {m: np.empty(L.shape, dtype=np.float64) for m in NAMES}
    for start in range(0, len(X), 8192):
        sl = slice(start, start + 8192)
        li = L[sl]
        r = {m: raw[level][m][sl] for m in ("CompetitiveJoint", "TreeRank", "LIrank")}
        partial, ctx = _common(X[sl], li, r, state["tables"])
        for name, p, v in _paths(ctx, li):
            partial[name] = p - params[name] * v
        partial[NAMES[-1]] = _joint(ctx, li, params[NAMES[-1]])
        for name, a in partial.items():
            if not np.isfinite(a).all():
                raise ValueError("invalid distance")
            out[name][sl] = np.clip(a, np.minimum(li, 0.5), li)
    return out
