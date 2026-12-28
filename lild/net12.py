"""LD v1.2 joint boundary distribution. Training reads q.y only for ix.
Inputs X,C,b,L,patch are anchor-relative, with no dependence on LI. A patch
has shape (4,2,40,80,3), outward normal by tangent, scales one and two.
Checkpoints contain CPU tensors and Python scalars; no executable model objects.
"""

import math, warnings
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def _index(q, ix):
    return np.arange(len(q.X))[ix].reshape(-1)


def _features(q, ix, tier):
    X = np.array(q.X[ix, : 12 if tier == 1 else 68], dtype=np.float32)
    L = np.asarray(q.L[ix], dtype=np.float32).clip(0)
    b = np.asarray(q.b[ix], float)
    wh = np.tile((b[:, 2:] - b[:, :2]).clip(1e-6), 2)
    s = (0.01 + 0.025 * (1 - X[:, 11:12]) + 1.5 / wh).astype("f")
    base = np.c_[X[:, :12], np.log(s), np.log(L + 0.0005), (L / s).clip(0, 2)]
    feats = [base]
    if tier >= 2:
        feats.extend([X[:, 12:], X[:, 20:28] / np.tile(s, 2), X[:, 52:56] / s])
    if tier >= 3:
        C = np.asarray(q.C[ix], dtype="f")
        c = C[:, :, 4:5]
        v = C[:, :, :4]
        n = (c > 0).sum(1).clip(1)
        dz = (v - X[:, None, 20:24]) * (c > 0)
        cov = dz.transpose(0, 2, 1) @ dz / n[:, :, None]
        slope = (dz * c).sum(1) / n / (0.001 + X[:, 16:17] ** 2)
        feats.extend(
            [
                cov.reshape(len(X), 16),
                slope,
                (dz * c).sum(1) / n,
                (c * v).sum(1) / ((c * c).sum(1) + 1e-4),
                np.square(c.sum(1)) / ((c * c).sum(1) + 1e-7),
            ]
        )
    f = np.concatenate(feats, 1).astype("f")
    if not np.isfinite(f).all() or not np.isfinite(L).all():
        raise ValueError("bad detector geometry")
    return f, s, L


def _iou(a, b):
    t = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).prod(
        -1
    )
    area = lambda x: (x[..., 2:] - x[..., :2]).prod(-1)
    return t / (area(a) + area(b) - t).clip(1e-8)


def _boxes(v):
    return v * np.array([-1, -1, 1, 1], dtype="f") + np.array([0, 0, 1, 1], dtype="f")


def _groups(C):
    # Greedy rank-ordered representative assignment. Padding is masked later.
    ret = []
    for first in range(0, len(C), 512):
        part = C[first : first + 512]
        box = _boxes(part[..., :4])
        valid = part[..., 4] > 0
        iou = _iou(box[:, :, None], box[:, None, :])
        g = np.zeros(valid.shape, dtype="int64")
        reps = np.zeros_like(valid)
        for i in range(valid.shape[1]):
            v = np.where(reps, iou[:, i], -1.0)
            new = v.max(1) < 0.9
            g[:, i] = np.where(new, i, v.argmax(1))
            reps[:, i] = new & valid[:, i]
        ret.append(g)
    return np.concatenate(ret)


def _association(q, ix, c, y):
    if getattr(q, "assoc", None) is not None:
        return np.array(q.assoc[ix], dtype="f")
    # A positive requires all competing cars. For sparse caches the target is
    # left missing except for definite negatives. Never read another split.
    b = np.array(q.b[ix], float)
    wh = np.tile(b[:, 2:] - b[:, :2], 2) * [-1, -1, 1, 1]
    G = b + wh * y
    cand = b[:, None] + wh[:, None] * c[:, :, :4]
    own = _iou(cand, G[:, None])
    z = np.where(own < 0.45, 0.0, -1.0)
    if getattr(q, "complete_gt", False):
        by = {}
        for j, k in enumerate(q.ids[ix]):
            by.setdefault(str(k).rsplit("_", 1)[0], []).append(j)
        for ii in by.values():
            comp = _iou(cand[ii, :, None], G[None, None, ii])
            for j, r in enumerate(ii):
                comp[j, :, j] = -1.0
            runner = comp.max(-1)
            z[ii] = np.where(
                np.abs(own[ii] - runner) < 0.05,
                -1.0,
                (own[ii] >= np.maximum(0.5, runner)).astype(float),
            )
    return z.astype("f")


def _cf_residual(q, ix, x, y, seed):
    if getattr(q, "oof", None) is not None:
        return y - np.array(q.oof[ix], dtype="f")
    # Cheap, tier-matched out-of-fold anchor regression when the outer
    # cross-fitting driver hasn't provided learned residuals.
    groups = np.asarray(q.group[ix])
    keys = np.random.default_rng(seed).permutation(np.unique(groups))
    if len(keys) < 2:
        raise ValueError("bias cross-fitting needs two distinct groups")
    fold = np.isin(groups, keys[::2])
    r = y.copy()
    for valid in (fold, ~fold):
        f = x[~valid]
        mean = f.mean(0)
        std = f.std(0).clip(0.001)
        t = np.c_[np.ones(len(x)), ((x - mean) / std).clip(-4, 4)]
        tr = t[~valid]
        co = np.linalg.solve(tr.T @ tr + np.eye(t.shape[1]) * 4, tr.T @ y[~valid])
        r[valid] -= t[valid] @ co
    return r


class _Data:
    def __init__(self, q, ix, tier, visual, ck=None, seed=0):
        self.q = q
        self.ix = ix
        self.visual = visual
        x, s, L = _features(q, ix, tier)
        if ck is None:
            self.center = x.mean(0)
            self.scale = x.std(0).clip(0.0001)
        else:
            self.center, self.scale = ck["center"].numpy(), ck["scale"].numpy()
        X = ((x - self.center) / self.scale).clip(-4, 4)
        self.x = {"x": X, "s": s, "L": L}
        if tier > 1:
            self.x["available"] = np.asarray(q.X[ix, 12] > 0)
        if tier == 4:
            C = np.array(q.C[ix], dtype="f")
            assert C.shape[1:] == (32, 5) and (np.diff(C[:, :, 4], axis=1) <= 1e-6).all()
            self.x["C"] = C
            self.x["groups"] = _groups(C)
        self.y = {}
        if ck is None:
            Y = np.array(q.y[ix], dtype="f")
            assert np.isfinite(Y).all() and np.all(1 + Y[:, :2] + Y[:, 2:] > 0)
            self.y["y"] = Y
            self.y["r"] = _cf_residual(q, ix, x, Y, seed)
            if tier == 4:
                self.y["assoc"] = _association(q, ix, C, Y)

    def batch(self, ii, device, flip=False):
        def make(x):
            return {k: torch.from_numpy(v[ii]).to(device) for k, v in x.items()}

        X = make(self.x)
        if self.visual:
            p = torch.from_numpy(np.ascontiguousarray(self.q.patch[self.ix[ii]])).to(device)
            assert tuple(p.shape[1:]) == (4, 2, 40, 80, 3)
            X["patch"] = p.flip(4) if flip else p
        return X, make(self.y)


def _mlp(d, h, out):
    return nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, out))


class _Visual(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(6, 10, (3, 5), (1, 3), padding=(1, 2)),
            nn.BatchNorm2d(10),
            nn.SiLU(),
            nn.Conv2d(10, 14, (3, 5), (1, 3), padding=(1, 2)),
            nn.BatchNorm2d(14),
            nn.SiLU(),
            nn.Conv2d(14, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.lower = _mlp(48 + 16 + 16, 32, 32)
        self.line = nn.Sequential(
            nn.Conv1d(32 + 16 + 2, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(24, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(12, 1, 1),
        )
        self.prior = nn.Linear(16, 2)
        self.end = nn.Linear(16, 2)
        self.register_buffer("grid", (torch.arange(40) - 19.5) / 10)
        self.register_buffer("mult", torch.tensor([1.0, 2.0]))

    def forward(self, p, g, L, s):
        n = len(p)
        grid = self.grid
        normal = grid * self.mult[:, None]
        z = p.reshape(-1, 40, 80, 3).permute(0, 3, 1, 2).float() / 255
        gray = z.mean(1, keepdim=True)
        edge = F.pad(gray[:, :, 1:] - gray[:, :, :-1], (0, 0, 0, 1))
        pos = normal * s[:, :, None, None]
        mask = (pos > L[:, :, None, None]) | (pos < (-1 - L.roll(2, 1))[:, :, None, None])
        mask = mask.reshape(-1, 1, 40, 1).expand(-1, 1, -1, 80).float()
        f = self.cnn(torch.cat(((z - z.mean((2, 3), True)) * 2, 4 * edge, 6 * edge.abs(), mask), 1))
        # 9 tangent bins. Bottom has separate left/center/right 3-bin descriptors.
        v = torch.cat((f.mean(3), f.amax(3)), 1).reshape(n, 4, 2, 32, 40).transpose(-1, -2)
        bottom = (
            f.reshape(n, 4, 2, 16, 40, 3, 3)[:, 3]
            .mean(-1)
            .permute(0, 1, 3, 4, 2)
            .reshape(n, 2, 40, 48)
        )
        lower = self.lower(
            torch.cat((bottom, v[:, 1, :, :, :16], g[:, 3, None, None].expand(-1, 2, 40, -1)), 3)
        )
        v = torch.cat((v[:, :3], (v[:, 3] + lower)[:, None]), 1)
        d = normal.expand(n, 4, 2, 40)
        inp = torch.cat(
            (v, g[:, :, None, None].expand(-1, -1, 2, 40, -1), d[..., None], d.abs()[..., None]), 4
        )
        mu, logscale = self.prior(g).unbind(-1)
        prior = (
            -1.7
            * (
                0.015
                + (
                    (d - mu[:, :, None, None])
                    / torch.exp((logscale - 0.52).clamp(-2, 1))[:, :, None, None]
                )
                ** 2
            ).sqrt()
        )
        logits = self.line(inp.reshape(-1, 40, 50).transpose(1, 2)).reshape(n, 4, 2, 40) + prior
        tails = self.end(g)[:, :, None].expand(-1, -1, 2, -1) - 3.0
        full = torch.cat((tails[..., :1], logits, tails[..., 1:]), -1)
        probs = logits.softmax(-1)
        features = (probs[..., None] * v).sum(3).reshape(n, 4, 64)
        # Median with within-bin interpolation for location-sensitive gradients.
        cum = probs.cumsum(-1)
        ix = (cum < 0.5).sum(-1, keepdim=True).clamp(0, 39)
        t = (0.5 - cum.gather(-1, ix)) / probs.gather(-1, ix).clamp_min(1.0e-8) + 1
        quant = (ix + t - 20).squeeze(-1) * self.mult / 10
        return features, v, full, quant


def _interpolate(v, u):
    # v [B,4,2,40,32], u [B,4,K] in scale-normalized coordinates
    p = (torch.stack((10.0 * u, 5.0 * u), 2) + 19.5).clamp(0, 39.0)
    a = p.floor().long()
    w = (p - a)[..., None]
    lo = v.gather(3, a[..., None].expand(-1, -1, -1, -1, 32))
    hi = v.gather(3, (a + 1).clamp_max(39)[..., None].expand(-1, -1, -1, -1, 32))
    return (lo + (hi - lo) * w).mean(2)


class _Candidate(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _mlp(13, 32, 32)
        self.rel = _mlp(32, 16, 2)
        self.loc = _mlp(96, 16, 1)
        self.group = _mlp(33, 16, 1)
        self.blank = nn.Linear(16, 1)
        self.readout = nn.Linear(32 + 12, 64)
        self.register_buffer("rank", torch.arange(32) / 32.0)

    def forward(self, C, G, s, g, v, shuffle):
        n = len(C)
        m = C[:, :, 4] > 0
        u = C[:, :, :4] / s[:, None]
        z = u.transpose(1, 2)
        q = C[:, :, 4]
        rank = self.rank.expand_as(q)
        if shuffle:
            order = torch.randperm(32, device=q.device)
            rank = rank[:, order]
            G = G[:, order]
            u = u[:, order]
            m = m[:, order]
            q = q[:, order]
            z = z[:, :, order]
        group = G[:, None].expand(-1, 4, -1)
        cnt = q.new_zeros(q.shape).scatter_add_(1, G, m.float()).gather(1, G)
        inputs = torch.cat(
            [
                u[:, None].expand(-1, 4, -1, -1),
                torch.stack(
                    [z, z.abs(), z.roll(2, 1), (z.abs() > 3.9).float(), (z.abs() > 1.95).float()],
                    -1,
                ),
                torch.stack((rank, q, (rank < 0.25).float(), cnt / 32), -1)[:, None].expand(
                    -1, 4, -1, -1
                ),
            ],
            3,
        )
        o = self.encoder(inputs.clamp(-8, 8))
        assoc, rel = self.rel(o).unbind(-1)
        assoc = assoc.mean(1)
        base = F.logsigmoid(assoc[:, None]) + F.logsigmoid(rel)

        def pool(vis):
            e = self.loc(torch.cat((o, vis, o * vis), 3)).squeeze(-1) + base
            e = e.masked_fill(~m[:, None], -1.0e4)
            mx = e.new_full(e.shape, -1.0e4).scatter_reduce(
                2, group, e, reduce="amax", include_self=True
            )
            ww = (e - mx.gather(2, group)).exp() * m[:, None]
            tot = ww.new_zeros(ww.shape).scatter_add(2, group, ww)
            w = ww / tot.gather(2, group).clamp_min(1.0e-8)
            summed = o.new_zeros(o.shape).scatter_add(
                2, group[..., None].expand_as(o), o * w[..., None]
            )
            logits = mx + self.group(torch.cat([summed, mx.clamp_min(-15)[..., None]], -1)).squeeze(
                -1
            )
            logits = logits.masked_fill(tot <= 0, -1.0e4)
            groupw = torch.cat((logits, self.blank(g)), 2).softmax(-1)
            weight = groupw.gather(2, group) * w
            stats = []
            for use in ((rank < 0.25) & m, (rank >= 0.25) & m):
                good = use[:, None]
                r = weight * good
                mass = r.sum(2)
                r = r / mass.clamp_min(1e-8)[:, :, None]
                avg = (z * r).sum(2)
                vals = [
                    mass,
                    avg,
                    ((z - avg[..., None]).square() * r).sum(2),
                    z.masked_fill(~good, -1e4).amax(2),
                    z.masked_fill(~good, 1e4).amin(2),
                    1 / (32 * r.square().sum(2).clamp_min(1e-7)),
                ]
                stats.extend([torch.where(mass > 0, a.clamp(-8, 8), 0.0) for a in vals])
            return self.readout(
                torch.cat(((weight[..., None] * (o + vis)).sum(2), torch.stack(stats, -1)), 2)
            )

        geom = pool(torch.zeros_like(o))
        joint = pool(_interpolate(v, z)) if v is not None else geom
        return geom, joint, assoc, rel, rank


def _from_edges(t):
    return torch.cat(
        ((t[..., 2:] - t[..., :2]) * 0.5, (1 + t[..., 2:] + t[..., :2]).clamp_min(0.02).log()), -1
    )


def _edges(t, L):
    d = 0.5 * torch.expm1(t[..., 2:].clamp(-4, 4))
    return torch.minimum(torch.cat((d - t[..., :2], d + t[..., :2]), -1), L)


def _valid(y):
    return ((1 + y[..., :2] + y[..., 2:]) > 1.0e-6).all(-1)


class _Net(nn.Module):
    def __init__(self, width, tier, visual):
        super().__init__()
        self.tier = tier
        self.visual = visual
        self.geo = _mlp(24, 48, 64)
        if tier >= 2:
            self.summ = _mlp(width - 24, 48, 64)
        if tier == 4:
            self.cand = _Candidate()
        if visual:
            self.im = _Visual()
        self.gside = nn.Linear(16, 64)
        if visual and tier >= 2:
            self.cross = nn.MultiheadAttention(64, 4, batch_first=True)
            self.norm = nn.LayerNorm(64)
        self.end = _mlp(256, 72, 25)
        self.repr = nn.Sequential(nn.LayerNorm(64), nn.SiLU())
        self.register_buffer("eye", torch.eye(4))
        self.register_buffer("prior_logits", torch.tensor([0.0, 0.0, 1.0, 1.0]))
        self.register_buffer("vc", torch.tensor([0.0, 0.0, 1.0, 1.0]))

    def forward(self, x, s, L, available=None, patch=None, C=None, groups=None):
        n = len(x)
        g = self.geo(x[:, :24]).reshape(n, 4, 16)
        base = self.gside(g)
        if self.visual:
            vf, loc, vl, q = self.im(patch, g, L, s)
            anchor = 0.8 * q[:, :, 0] + 0.2 * q[:, :, 1]
        else:
            vf = 0.0
            loc = vl = None
            anchor = s * 0
        if self.tier >= 2:
            cf = self.summ(x[:, 24:])[:, None]
        else:
            cf = 0.0
            available = torch.zeros(n, device=x.device, dtype=torch.bool)
        cand = None
        if self.tier == 4:
            feat, joint, assoc, rel, rank = self.cand(C, groups, s, g, loc, self.training)
            cand = (assoc, rel, rank)
            cf = cf + feat
            joint = cf + (joint - feat)
        else:
            joint = cf
        mix = base + joint + vf
        if self.tier >= 2 and self.visual:
            u = base + joint
            mix = self.norm(
                mix
                + self.cross(u, vf, vf, need_weights=False)[0]
                + self.cross(vf, u, u, need_weights=False)[0]
            )
        h = self.repr(torch.stack((base, base + cf, base + vf, mix), 1))
        a = self.end(h.flatten(2))
        direct = a[:, :, :4] + anchor[:, None] * self.vc[None, :, None]
        bias = a[:, :, 4:8]
        mu = _from_edges((direct + 0.20 * bias).clamp(-5, 5) * s[:, None])
        factor = 0.20 * a[:, :, 8:24].reshape(n, 4, 4, 4)
        diag = F.softplus(torch.diagonal(factor, dim1=2, dim2=3) - 0.20)
        scale = torch.cat((0.7 * s[:, :2], 1.4 * s[:, :2]), 1)
        A = (torch.tril(factor, -1) + torch.diag_embed(diag)) * scale[:, None, :, None]
        # Explicit extra noise in _sample realizes AA^T + 1e-5 I.
        vis = torch.full_like(available, self.visual)
        mask = torch.stack((torch.ones_like(available), available, vis, available & vis), 1)
        logits = (a[:, :, 24] + self.prior_logits).masked_fill(~mask, -1.0e4)
        return mu, A, logits, direct * s[:, None], bias * s[:, None], cand, vl


def _sample(mu, A, eps, L):
    z = mu[:, :, None] + (eps[..., :4] @ A.transpose(2, 3)) + math.sqrt(1.0e-5) * eps[..., 4:]
    return _edges(z, L[:, None, None])


def _loss(pred, X, Y):
    mu, A, logits, direct, bias, cand, vis = pred
    y = Y["y"]
    s = X["s"]
    L = X["L"]
    w = logits.softmax(1)
    eps = torch.randn(len(y), 4, 16, 8, device=y.device)
    d = _sample(mu, A, eps, L)
    # Outside-frame proposals are overwhelmingly rare after normalization.
    # Discard their contribution in training, resample in inference.
    valid = _valid(d)
    d = torch.where(valid[..., None], d, torch.zeros_like(d))
    mass = w[:, :, None] * valid.float()
    mass = mass / mass.sum((1, 2), keepdim=True).clamp_min(1.0e-8)

    def dist(t):
        return torch.linalg.vector_norm(t, dim=-1) + 0.5 * t.abs().mean(-1)

    first = (mass * dist(d - y[:, None, None])).sum((1, 2))
    left, right = d.chunk(2, 2)
    pairs = dist(left[:, :, None] - right[:, None])
    a, b = mass.chunk(2, 2)
    wt = a[:, :, None] * b[:, None]
    second = (wt * pairs).sum((1, 2, 3)) / wt.sum((1, 2, 3)).clamp_min(1e-12)
    loss = (first - 0.5 * second).mean()
    q = (mass[..., None] * torch.sigmoid((0.01 - d.abs()) / 0.002)).sum((1, 2))
    loss = loss + 0.2 * F.mse_loss(q, (y.abs() <= 0.01).float())
    # Detached component samples determine the mixture median target.
    val, idx = d.detach().flatten(1, 2).sort(1)
    ordered = mass.detach().flatten(1, 2)[..., None].expand_as(val).gather(1, idx)
    med = val.gather(1, (ordered.cumsum(1) < 0.5).sum(1, keepdim=True).clamp(max=63))[:, 0]
    loss = loss + 0.1 * F.smooth_l1_loss((direct * w[:, :, None]).sum(1), med, beta=0.01)
    loss = loss + 0.1 * F.mse_loss((bias * w[:, :, None]).sum(1), Y["r"])
    if vis is not None:
        pos = torch.stack((y / s, (y / s) * 0.5), -1)
        label = (pos * 10 + 20).floor().long().clamp(-1, 40) + 1
        loss = loss + 0.2 * F.cross_entropy(vis.reshape(-1, 42), label.flatten())
    if cand is not None:
        assoc, rel, rank = cand
        j = (rank * 32).long()
        c = X["C"].gather(1, j[..., None].expand(-1, -1, 5))
        ok = c[:, :, 4] > 0
        z = Y["assoc"].gather(1, j)

        def bce(p, v, m):
            l = F.binary_cross_entropy_with_logits(p, v, reduction="none") * m
            return (l.sum(-1) / m.sum(-1).clamp_min(1)).mean()

        rt = torch.exp(-((c[:, :, :4] - y[:, None]) / s[:, None]).abs())
        loss = loss + 0.1 * (
            bce(assoc, z.clamp(0, 1), ok & (z >= 0)) + bce(rel, rt.transpose(1, 2), ok[:, None])
        )
    return loss


def _load(ck, device):
    model = _Net(len(ck["center"]), ck["tier"], ck["visual"])
    model.load_state_dict(ck["state"])
    return model.to(device).eval()


def fit(q, ix, tier, visual, seed, epochs=9, device="cpu"):
    ix = _index(q, ix)
    tier = int(tier)
    visual = bool(visual)
    seed = int(seed)
    if tier not in (1, 2, 3, 4) or epochs < 1 or not len(ix):
        raise ValueError("bad training parameters")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = _Data(q, ix, tier, visual, seed=seed)
    net = _Net(len(data.center), tier, visual).to(device).train()
    optim = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.003)
    losses = []
    for epoch in range(epochs):
        if epochs >= 3 and epoch == epochs - 2:
            optim.param_groups[0]["lr"] = 0.001
        total = torch.zeros((), device=device)
        for batch in np.array_split(rng.permutation(len(ix)), math.ceil(len(ix) / 32)):
            X, Y = data.batch(batch, device, rng.random() < 0.5)
            optim.zero_grad(set_to_none=True)
            loss = _loss(net(**X), X, Y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 4)
            optim.step()
            total += loss.detach() * len(batch)
        losses.append(float(total.cpu()) / len(ix))
        if not math.isfinite(losses[-1]):
            raise ArithmeticError("nonfinite training objective")
    return {
        "tier": tier,
        "visual": visual,
        "seed": seed,
        "epochs": int(epochs),
        "loss": losses,
        "center": torch.tensor(data.center),
        "scale": torch.tensor(data.scale),
        "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "temperature": 1.0,
        "n": len(ix),
        "association_supervised": int((data.y["assoc"] >= 0).sum()) if tier == 4 else 0,
    }


def _qmc(seed, device):
    uni = torch.quasirandom.SobolEngine(9, scramble=True, seed=seed).draw(2048)
    return uni[:, 0].to(device), torch.special.ndtri(uni[:, 1:].clamp(1.0e-7, 1 - 1.0e-7)).to(
        device
    )


def _mixsample(mu, A, w, L, u, eps):
    def generate(a, b):
        i = (u[None, a:b, None] > w.cumsum(1)[:, None, :3]).sum(-1)
        k = torch.arange(len(mu), device=mu.device)[:, None]
        z = (
            mu[k, i]
            + torch.einsum("bnij,nj->bni", A[k, i], eps[a:b, :4])
            + math.sqrt(1e-5) * eps[a:b, 4:]
        )
        return _edges(z, L[:, None])

    d = generate(0, 128)
    valid = _valid(d)
    if not bool(valid.all()):
        all_draws = torch.cat((d, generate(128, 1152)), 1)
        v = _valid(all_draws)
        idx = torch.arange(1152, device=mu.device).expand_as(v).masked_fill(~v, 1152)
        idx = idx.topk(128, dim=1, largest=False, sorted=True).values
        d = all_draws.gather(1, idx.clamp_max(1151)[..., None].expand(-1, -1, 4))
        failed = idx[:, 127] == 1152
        if bool(failed.any()):
            d[failed] = 0
            warnings.warn(
                "LD12 no 128 valid scenarios after 1024 extra draws, original fallback count %d"
                % int(failed.sum())
            )
    return d


def _peaks(vis, s, L):
    if vis is None:
        return s.new_zeros((len(s), 2, 4))
    p = vis[:, :, :, 1:-1].softmax(-1).reshape(-1, 1, 40)
    good = p == F.max_pool1d(p, 3, 1, 1)
    peaks = p.masked_fill(~good, -1).reshape(len(s), 4, 80)
    v, k = peaks.topk(2, dim=2)
    offset = ((k % 40) - 19.5) / 10 * (1 + (k >= 40).float())
    return torch.minimum(torch.where(v >= 0, offset, 0.0) * s[..., None], L[..., None]).transpose(
        1, 2
    )


@torch.no_grad()
def _batches(ck, q, ix, device):
    data = _Data(q, ix, ck["tier"], ck["visual"], ck=ck)
    net = _load(ck, device)
    for start in range(0, len(ix), 96):
        X, _ = data.batch(slice(start, start + 96), device)
        yield X, net(**X)


@torch.no_grad()
def calibrate(model, q, ix, device="cpu"):
    """Temperature estimated from separate groups using joint energy score."""
    ix = _index(q, ix)
    if not len(ix):
        raise ValueError("empty calibration sample")
    temps = [1.0, 0.7, 1.5, 2.0]
    total = np.zeros(len(temps))
    u, eps = _qmc(model["seed"] + 99, device)
    start = 0
    for X, (mu, A, logits, *_) in _batches(model, q, ix, device):
        end = start + len(mu)
        y = torch.as_tensor(q.y[ix[start:end]], device=device, dtype=mu.dtype)
        for j, temp in enumerate(temps):
            d = _mixsample(mu, A, (logits / temp).softmax(1), X["L"], u, eps)
            d1, d2 = d.chunk(2, dim=1)
            total[j] += float(
                (d - y[:, None]).norm(dim=2).mean(1).sum()
                - 0.5 * (d1 - d2).norm(dim=2).mean(1).sum()
            )
        start = end
    return dict(model, temperature=temps[int(total.argmin())], calibration_n=len(ix))


@torch.no_grad()
def draws(model, q, ix, device="cpu", return_aux=False):
    """No GT or LI accesses at inference. Optional visual peaks, uncertainty, q."""
    ix = _index(q, ix)
    if not len(ix):
        raise ValueError("empty draw request")
    u, eps = _qmc(model["seed"], device)
    rows = []
    aux = {"quality": [], "expert_dispersion": [], "peaks": [], "medians": []}
    for X, (mu, A, logits, _, _, _, vis) in _batches(model, q, ix, device):
        w = (logits / model["temperature"]).softmax(1)
        d = _mixsample(mu, A, w, X["L"], u, eps)
        rows.append(d.cpu().numpy())
        if return_aux:
            loc = _edges(mu, X["L"][:, None])
            aux["medians"].append(torch.where((w > 0)[:, :, None], loc, loc[:, 0:1]).cpu().numpy())
            disp = (
                ((loc - (loc * w[..., None]).sum(1, keepdim=True)).square() * w[..., None])
                .sum(1)
                .sqrt()
            )
            aux["quality"].append((d.abs() <= 0.01).float().mean(1).cpu().numpy())
            aux["expert_dispersion"].append(disp.cpu().numpy())
            aux["peaks"].append(_peaks(vis, X["s"], X["L"]).cpu().numpy())
    ans = np.minimum(np.concatenate(rows).astype(np.float64), q.L[ix, None])
    if not np.isfinite(ans).all() or not (1 + ans[:, :, :2] + ans[:, :, 2:] > 0).all():
        raise ValueError("invalid draws")
    return (ans, {k: np.concatenate(v) for k, v in aux.items()}) if return_aux else ans


@torch.no_grad()
def peaks(model, q, ix, device="cpu"):
    return np.concatenate(
        [
            _peaks(p[-1], X["s"], X["L"]).cpu().numpy()
            for X, p in _batches(model, q, _index(q, ix), device)
        ]
    )


def selftest(device="cpu"):
    from types import SimpleNamespace

    rng = np.random.default_rng(13)
    n = 16
    z = rng.normal(0, 0.1, (n, 84))
    z[:, 11] = 0.8
    z[:, 12] = 4
    c = np.zeros((n, 32, 5), "f")
    c[1:, :4, :4] = rng.normal(0, 0.03, (n - 1, 4, 4))
    c[1:, :4, 4] = [0.6, 0.55, 0.4, 0.3]
    z[0, 12] = 0
    q = SimpleNamespace(
        X=z,
        C=c,
        b=np.tile([10, 10, 70, 90], (n, 1)),
        L=np.full((n, 4), 0.1),
        group=np.arange(n),
        ids=np.asarray(["im%d_0" % i for i in range(n)]),
        complete_gt=True,
        patch=rng.integers(0, 256, (n, 4, 2, 40, 80, 3), dtype=np.uint8),
        y=rng.normal(0, 0.03, (n, 4)),
    )
    q.L[0, 3] = 0.0
    for t, v in [(1, False), (2, True), (3, False), (4, False), (4, True)]:
        ck = fit(q, np.arange(10), t, v, 1501, epochs=1, device=device)
        ck = calibrate(ck, q, np.arange(10, 13), device=device)
        test = SimpleNamespace(X=q.X, C=q.C, b=q.b, L=q.L, patch=q.patch)
        ix = np.array([0, 13, 14, 15])
        d, aux = draws(ck, test, ix, device=device, return_aux=True)
        assert (
            d.shape == (4, 128, 4)
            and aux["peaks"].shape == (4, 2, 4)
            and (d <= q.L[ix, None]).all()
        )
        test.a = np.ones_like(q.L) * 10
        if not v:
            test.patch = None
        if t == 1:
            test.C = None
            test.X = q.X.copy()
            test.X[:, 12:] = np.nan
        np.testing.assert_allclose(draws(ck, test, ix, device=device), d, atol=1e-6)
        print("net12 ok", t, v, round(ck["loss"][-1], 5), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    selftest()
