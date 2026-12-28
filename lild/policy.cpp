// Score boxes against a fixed set of boundary samples. All offsets use the original box.
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using namespace std;
using D = array<double, 4>;
using M = array<double, 3>;
inline D read4(const double *x) { return {x[0], x[1], x[2], x[3]}; }
inline D project(D x, const D &a) {
    for (int j = 0; j < 4; j++)
        x[j] = max(-.49, min(x[j], a[j]));
    return x;
}
inline double area(const D &d) { return (1 + d[0] + d[2]) * (1 + d[1] + d[3]); }
inline double norm1(const D &d) { return abs(d[0]) + abs(d[1]) + abs(d[2]) + abs(d[3]); }
inline double dot(const M &x, const M &y) { return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; }
inline double least(const M &x) { return min(x[0], min(x[1], x[2])); }
inline double mean(const M &x) { return (x[0] + x[1] + x[2]) / 3.; }
inline double qtile(const vector<double> &x, double q) {
    double u = q * (x.size() - 1);
    int t = int(u);
    return x[t] + (u - t) * (x[min(t + 1, (int)x.size() - 1)] - x[t]);
}
template <int N> struct Values {
    double x[N];
    int k = 0;
    void add(double d) {
        for (int i = 0; i < k; i++)
            if (x[i] == d)
                return;
        x[k++] = d;
    }
    double operator[](int i) const { return x[i]; }
};
struct Pick {
    double score = 0;
    D d = {};
    void put(double s, const D &x) {
        if (s > score || (s == score && norm1(x) < norm1(d))) {
            score = s;
            d = x;
        }
    }
};
struct Eval {
    D d;
    M g, c;
    double p, s, u, rob, cal, raw, risk;
};
struct Owner {
    static constexpr int B = 512;
    int n, k;
    double g[B], ig[B], l[B], r[B], t[B], b[B], init[B];
    M base = {};
    double f0 = 0;
    D frame, gate, q, v, u, pen, ct[3], quant[10], expert[6], vis[2], mix{}, winner{}, med{}, avg{};
    double rho[6], prob0 = 0.;
    double eta, beta, gamma, alpha, tail, xi;
    int best, theta, neutral;
    const double *head, *w6, *w10;
    M lam[24];
    // On a hash collision, recompute the score for the requested coordinates.
    static constexpr int H = 8192;
    unsigned stamp[H] = {}, epoch = 0;
    Eval cache[H];
    unsigned hash(const D &d) {
        uint64_t a[4];
        memcpy(a, d.data(), 32);
        uint64_t key = 0;
        for (int j = 0; j < 4; j++) {
            uint64_t x = a[j];
            x ^= x >> 31;
            x *= 0xd6e8feb86659fd93ull;
            x ^= x >> 32;
            key = key * 0x9e3779b97f4a7c15ull + x;
        }
        return unsigned((key * 0x9e3779b97f4a7c15ull) >> (64 - 13));
    }
    inline double cost(const D &d) {
        double p = 0;
        for (int j = 0; j < 4; j++)
            p += pen[j] * abs(d[j]);
        return eta * p;
    }
    inline double tail_score(const D &d) {
        double inv = 1. / area(d), ar = area(d);
        double vals[B];
        for (int i = 0; i < n; i++) {
            double x = max(0., 1 + min(d[0], l[i]) + min(d[2], r[i])) *
                       max(0., 1 + min(d[1], t[i]) + min(d[3], b[i]));
            vals[i] = x * (ig[i] + inv + 1. / (g[i] + ar - x)) / 3 - init[i];
        }
        int m = int(n * alpha);
        double f = n * alpha - m;
        nth_element(vals, vals + m, vals + n);
        double s = vals[m] * f;
        for (int i = 0; i < m; i++)
            s += vals[i];
        return s / (n * alpha);
    }
    inline M adj(const double *w, const double *x) const {
        M a = {};
        for (int h = 0; h < 3; h++)
            for (int i = 0; i < 14; i++)
                a[h] += x[i] * w[14 * h + i];
        return a;
    }
    inline void features(const D &d, const M &z, double ar, double *x) {
        for (int i = 0; i < 4; i++) {
            x[i] = d[i];
            x[4 + i] = abs(d[i]);
        }
        x[8] = ar - 1;
        x[9] = (base[1] + z[1]) * ar - base[1];
        x[10] = x[8] - x[9];
        for (int h = 0; h < 3; h++)
            x[11 + h] = z[h];
    }
    inline Eval &eval(const D &d) {
        unsigned id = hash(d);
        Eval &z = cache[id];
        if (stamp[id] == epoch && z.d == d)
            return z;
        stamp[id] = epoch;
        z.d = d;
        double R = 0, I = 0, J = 0, miss = 0, ar = area(d);
#if defined(__GNUC__)
#pragma omp simd reduction(+ : R, I, J, miss)
#endif
        for (int i = 0; i < n; i++) {
            double x = max(0., 1 + min(d[0], l[i]) + min(d[2], r[i])) *
                       max(0., 1 + min(d[1], t[i]) + min(d[3], b[i]));
            R += x * ig[i];
            I += x;
            J += x / (ar + g[i] - x);
            miss += x < .90 * g[i] ? 1. : 0.;
        }
        if (d == D{}) {
            base = {R / n, I / n, J / n};
            prob0 = miss / n;
        }
        z.g = {R / n - base[0], I / n / ar - base[1], J / n - base[2]};
        z.risk = miss / n - prob0;
        z.p = cost(d);
        z.s = mean(z.g);
        z.u = z.s - z.p;
        z.rob = -1e8;
        double x[14];
        features(d, z.g, ar, x);
        M ac = adj(w6, x), sig = adj(w6 + 42, x);
        z.raw = z.cal = 1e8;
        for (int h = 0; h < 3; h++) {
            z.c[h] = z.g[h] + ac[h];
            double ra = z.g[h] - gamma * max(0., sig[h]);
            z.raw = min(z.raw, ra);
            z.cal = min(z.cal, ra + ac[h]);
        }
        return z;
    }
    double robust(Eval &z) {
        if (z.rob < -1.e7)
            z.rob = tail_score(z.d);
        return z.rob;
    }
    void prep(const double *Y, const double *C, const double *F, const double *K) {
        epoch++;
        head = F;
        frame = read4(F);
        gate = project(read4(F + 4), frame);
        q = read4(F + 8);
        v = read4(F + 12);
        u = read4(F + 16);
        w6 = F + 76;
        w10 = F + 160;
        eta = K[0];
        beta = K[1] * (norm1(q) + norm1(v)) * .25;
        gamma = K[2];
        alpha = K[3];
        tail = K[4];
        xi = K[5];
        best = (int)K[6];
        theta = (int)K[7];
        neutral = (int)K[8];
        int num = 0;
        lam[num++] = {1. / 3, 1. / 3, 1. / 3};
        for (int i = 0; i <= 4; i++)
            for (int j = 0; j <= 4 - i; j++)
                lam[num++] = {.25 * i, .25 * j, .25 * (4 - i - j)};
        for (int i = 0; i < 8; i++)
            lam[i + 16] = lam[i];
        vector<double> a(n);
        double qq[10] = {.35, .50, .55, .65, .20, .40, .60, .80, .25, .75};
        for (int j = 0; j < 4; j++) {
            pen[j] = q[j] + v[j] + u[j];
            for (int i = 0; i < n; i++)
                a[i] = Y[4 * i + j];
            sort(a.begin(), a.end());
            for (int h = 0; h < 10; h++)
                quant[h][j] = qtile(a, qq[h]);
        }
        for (int i = 0; i < n; i++) {
            D y = read4(Y + 4 * i);
            l[i] = y[0];
            t[i] = y[1];
            r[i] = y[2];
            b[i] = y[3];
            g[i] = area(y);
            ig[i] = 1 / g[i];
            double x = max(0., 1 + min(l[i], 0.) + min(r[i], 0.)) *
                       max(0., 1 + min(t[i], 0.) + min(b[i], 0.));
            init[i] = x * (ig[i] + 1. + 1. / (1 + g[i] - x)) / 3;
            a[i] = log(g[i]);
        }
        sort(a.begin(), a.end());
        rho[0] = 0;
        for (int i = 0; i < 5; i++)
            rho[i + 1] = qtile(a, .1 + .15 * i + .10 * (i >= 2) + .10 * (i >= 3));
        D cent{}, size{};
        for (int j = 0; j < 2; j++) {
            for (int i = 0; i < n; i++)
                a[i] = .5 * (Y[4 * i + j + 2] - Y[4 * i + j]);
            sort(a.begin(), a.end());
            for (int i = 0; i < 3; i++)
                ct[i][j] = qtile(a, .25 * (i + 1));
            cent[j] = -ct[1][j];
            cent[j + 2] = ct[1][j];
            for (int i = 0; i < n; i++)
                a[i] = .5 * (Y[4 * i + j + 2] + Y[4 * i + j]);
            sort(a.begin(), a.end());
            size[j] = size[j + 2] = qtile(a, .5);
        }
        vector<D> menu = {gate, quant[0], quant[1], quant[2], quant[3], cent, size};
        for (int i = 0; i < 4; i++)
            menu.push_back(read4(F + 36 + i * 4));
        for (int j = 0; j < 2; j++) {
            int i0 = j ? 8 : 0, i1 = j ? 32 : 8;
            D d = {};
            bool ok = true;
            for (int h = 0; h < 4; h++) {
                vector<pair<double, double>> x;
                double s = 0;
                for (int i = i0; i < i1; i++)
                    if (C[5 * i + 4] > 0) {
                        x.emplace_back(C[5 * i + h], C[5 * i + 4]);
                        s += C[5 * i + 4];
                    }
                if (s == 0) {
                    ok = false;
                    break;
                }
                sort(x.begin(), x.end());
                s *= .5;
                for (auto p : x)
                    if ((s -= p.second) <= 0) {
                        d[h] = p.first;
                        break;
                    }
            }
            if (ok)
                menu.push_back(d);
        }
        eval(D{});
        Pick p[4];
        double tie = 0;
        for (D a0 : menu) {
            D d = project(a0, frame);
            Eval &z = eval(d);
            p[0].put(z.s, d);
            p[1].put(z.cal, d);
            p[2].put(.75 * z.s + .25 * robust(z), d);
            double v0 = least(z.g);
            if (v0 > p[3].score || (v0 == p[3].score && z.s > tie)) {
                p[3] = {v0, d};
                tie = z.s;
            }
        }
        expert[0] = {};
        for (int i = 0; i < 4; i++)
            expert[i + 1] = p[i].d;
        expert[5] = gate;
        for (int h = 0; h < 4; h++) {
            double aa[5], mx = -1;
            mix[h] = avg[h] = 0;
            for (int i = 0; i < 6; i++) {
                double wt = F[52 + h * 6 + i];
                if (i < 5) {
                    aa[i] = expert[i][h];
                    avg[h] += .2 * aa[i];
                }
                mix[h] += wt * expert[i][h];
                if (wt > mx) {
                    winner[h] = expert[i][h];
                    mx = wt;
                }
            }
            sort(aa, aa + 5);
            med[h] = aa[2];
        }
        vis[0] = read4(F + 28);
        vis[1] = read4(F + 32);
    }

    struct Top {
        D d[16];
        double val[16], lo = -1;
        int n = 0, ix = 0;
        void put(const D &x, double v) {
            if (v <= lo)
                return;
            if (n < 16) {
                d[n] = x;
                val[n++] = v;
                if (n < 16)
                    return;
            } else {
                d[ix] = x;
                val[ix] = v;
            }
            ix = 0;
            lo = val[0];
            for (int i = 1; i < 16; i++)
                if (val[i] < lo) {
                    ix = i;
                    lo = val[i];
                }
        }
    };
    D occupancy(const D &a) {
        Values<9> z[4];
        double *y[4] = {l, t, r, b};
        bool pos = true;
        for (int h = 0; h < 4; h++) {
            for (int i = 0; i < 5; i++)
                z[h].add(min(a[h], expert[i][h]));
            for (int i = 4; i < 8; i++)
                z[h].add(max(-.49, min(a[h], quant[i][h])));
            if (*min_element(y[h], y[h] + n) < -.51)
                pos = false;
        }
        // E[T], E[T/G] via integral of the empirical occupancy field.
        // Expanding (1+l+r)*(1+t+b) gives exact univariate/bivariate lookup tables.
        double table[4][9][9][2], dc[4][9][B];
        if (pos) {
            for (int h = 0; h < 4; h++)
                for (int i = 0; i < z[h].k; i++)
                    for (int s = 0; s < n; s++)
                        dc[h][i][s] = .5 + min(y[h][s], z[h][i]);
            for (int h = 0; h < 4; h++) {
                int x = h / 2 * 2, yy = h % 2 * 2 + 1;
                for (int i = 0; i < z[x].k; i++)
                    for (int j = 0; j < z[yy].k; j++) {
                        double u0 = 0, u1 = 0;
#if defined(__GNUC__)
#pragma omp simd reduction(+ : u0, u1)
#endif
                        for (int s = 0; s < n; s++) {
                            double v0 = dc[x][i][s] * dc[yy][j][s];
                            u0 += v0;
                            u1 += v0 * ig[s];
                        }
                        table[h][i][j][0] = u0 / n;
                        table[h][i][j][1] = u1 / n;
                    }
            }
        }
        Top top[5];
        D d;
        for (int i = 0; i < z[0].k; i++)
            for (int j = 0; j < z[1].k; j++)
                for (int u = 0; u < z[2].k; u++)
                    for (int v = 0; v < z[3].k; v++) {
                        d = {z[0][i], z[1][j], z[2][u], z[3][v]};
                        double pp, rr;
                        if (pos) {
                            auto sum4 = [&](int s) {
                                return table[0][i][j][s] + table[1][i][v][s] + table[2][u][j][s] +
                                       table[3][u][v][s];
                            };
                            pp = sum4(0) / area(d);
                            rr = sum4(1);
                        } else {
                            auto &w = eval(d);
                            pp = w.g[1] + base[1];
                            rr = w.g[0] + base[0];
                        }
                        for (int h = 0; h < 5; h++)
                            top[h].put(d, pp + .25 * h * (rr - pp));
                    }
        Pick p;
        for (auto &w : top)
            for (int h = 0; h < w.n; h++)
                p.put(eval(w.d[h]).u, w.d[h]);
        return p.d;
    }
    struct Choices {
        Pick m1, m2, m4, m5, m6, m7, c7, c8, c9;
    };
    inline void joint(const D &d, Choices &z, Eval &s) {
        z.m6.put(s.cal, d);
        z.c9.put(s.raw, d);
        if (s.u > z.m7.score - 1.e-15)
            z.m7.put(s.u + tail * (robust(s) - s.s), d);
    }
    void combo(const D &a, Choices &z, int sign) {
        Values<5> c[4];
        for (int h = 0; h < 4; h++)
            for (int i = 0; i < 5; i++)
                c[h].add(max(-.49, min(a[h], expert[i][h] * sign)));
        for (int i = 0; i < c[0].k; i++)
            for (int j = 0; j < c[1].k; j++)
                for (int u = 0; u < c[2].k; u++)
                    for (int v = 0; v < c[3].k; v++) {
                        D d = {c[0][i], c[1][j], c[2][u], c[3][v]};
                        auto &s = eval(d);
                        z.m2.put(s.u, d);
                        if (sign > 0) {
                            z.m1.put(s.u, d);
                            joint(d, z, s);
                        }
                    }
    }
    int axis(double w, int j, const D &a, Values<6> &z) {
        double low = max(w - a[j], -.49 - w), hi = min(w + .49, a[j + 2] - w);
        if (hi < low)
            return 0;
        z.add(max(low, min(0., hi)));
        z.add(low);
        z.add(hi);
        for (auto &p : ct)
            z.add(max(low, min(p[j], hi)));
        return z.k;
    }
    struct Bound {
        double wx, wy, scale, ux[2], cx[2], hx[2], slope[3], rhs[3], mS, S, raw, mr, cr;
        double lx[4], lc[4];
        double mincap[4], static_lo[2], static_hi[2];
        bool viable;
        Choices center;
        bool ready;
        double loss(int h, double x) const { return max(0., abs(ux[h] * x - cx[h]) - hx[h]); }
        bool can(double x, double y, const D &d) const {
            double dT = max(loss(0, x), loss(1, y));
            if (S - mS * dT >= -1.e-11 || raw - mr * dT >= -1.e-11)
                return true;
            for (int j = 0; j < 3; j++) {
                double s = rhs[j] - slope[j] * dT;
                if (s + lx[j] * abs(x) + lc[j] * abs(y) < -1.e-11)
                    return false;
            }
            return true;
        }
    };
    Bound hv[54];
    int sz;
    void init_bound(int m, int i, Bound &h) {
        h.wx = .5 * (exp(.5 * rho[m] + .05 * i) - 1);
        h.wy = .5 * (exp(.5 * rho[m] - .05 * i) - 1);
        double w = 1 + 2 * h.wx, hh = 1 + 2 * h.wy, ar = w * hh;
        M v0 = {}, mn = {1e9, 1e9, 1e9};
        double mt = 0, fx = 0, fy = 0, tx = 0, ty = 0, bx = 0, by = 0, maxJ = 0;
        for (int s = 0; s < n; s++) {
            double gw = 1 + l[s] + r[s], gh = 1 + t[s] + b[s], u = min(w, gw), v = min(hh, gh),
                   x = u * v;
            double den = 1 / (ar + g[s] - x);
            mt += x;
            v0[0] += x * ig[s];
            v0[1] += x / ar;
            v0[2] += x * den;
            mn[0] = min(mn[0], ig[s]);
            mn[1] = 1 / ar;
            mn[2] = min(mn[2], 1 / (ar + g[s]));
            maxJ = max(maxJ, (ar + g[s]) * den * den);
            if (l[s] >= -.51 && r[s] >= -.51) {
                fx += v;
                tx += .5 * v * (r[s] - l[s]);
                bx += .5 * v * abs(gw - w);
            }
            if (t[s] >= -.51 && b[s] >= -.51) {
                fy += u;
                ty += .5 * u * (b[s] - t[s]);
                by += .5 * u * abs(gh - hh);
            }
        }
        for (int j = 0; j < 3; j++)
            v0[j] = v0[j] / n - base[j];
        h.S = mean(v0);
        h.mS = mean(mn);
        h.raw = least(v0);
        h.mr = least(mn);
        h.ux[0] = fx / n;
        h.ux[1] = fy / n;
        h.cx[0] = tx / n;
        h.cx[1] = ty / n;
        h.hx[0] = bx / n;
        h.hx[1] = by / n;
        double a0[14];
        features(D{}, v0, ar, a0);
        M corr = adj(w6, a0);
        double mxg = 0;
        for (int s = 0; s < n; s++)
            mxg = max(mxg, ig[s]);
        double bounds[3] = {mxg, 1 / ar, maxJ};
        double wt = 0.;
        h.viable = true;
        for (int j = 0; j < 3; j++) {
            const double *c = w6 + j * 14;
            double sl = mn[j] + c[9] - c[10];
            for (int z = 0; z < 3; z++)
                sl += c[z + 11] * (c[z + 11] >= 0 ? mn[z] : bounds[z]);
            double r0 = v0[j] + corr[j] + max(0., -sl) * mt / n;
            for (int u = 0; u < 4; u++)
                r0 += c[u] * (u % 2 ? h.wy : h.wx) + max(0., c[u + 4]) * abs(u % 2 ? h.wy : h.wx);
            h.rhs[j] = r0;
            h.slope[j] = max(0., sl);
            h.lx[j] = abs(c[2] - c[0]) + max(0., c[4]) + max(0., c[6]);
            h.lc[j] = abs(c[3] - c[1]) + max(0., c[5]) + max(0., c[7]);
            if (max(h.S, h.raw) < -1.e-11 &&
                r0 + (.49 + h.wx) * h.lx[j] + (.49 + h.wy) * h.lc[j] < -1.e-11)
                h.viable = false;
        }
        h.ready = false;
    }
    void init_shape() {
        sz = 0;
        for (int m = 0; m < 6; m++)
            for (int i = -4; i <= 4; i++) {
                Bound &h = hv[sz];
                init_bound(m, i, h);
                if (!h.viable)
                    continue;
                h.scale = m * 10 + (i + 4);
                for (int j = 0; j < 2; j++) {
                    double w = j ? h.wy : h.wx;
                    h.static_lo[j] = max(-.49 - w, min(0., ct[0][j]));
                    h.static_hi[j] = min(.49 + w, max(0., ct[2][j]));
                    h.mincap[j] = w - h.static_lo[j];
                    h.mincap[j + 2] = w + h.static_hi[j];
                }
                sz++;
            }
    }
    void work(Bound &h, int m, int i, double x, double y, Choices &z) {
        D d = {h.wx - x, h.wy - y, h.wx + x, h.wy + y};
        if (!h.can(x, y, d))
            return;
        auto &e = eval(d);
        z.m5.put(e.u - beta * abs(rho[m]), d);
        joint(d, z, e);
        if (m == 0) {
            z.m4.put(e.u, d);
            if (i == 0)
                z.c7.put(e.u, d);
            if (x == 0. && y == 0.)
                z.c8.put(e.u, d);
        }
    }
    void exchange(const D &a, Choices &z) {
        for (int j = 0; j < sz; j++) {
            Bound &h = hv[j];
            double wx = h.wx, wy = h.wy;
            int m = int(h.scale) / 10, i = int(h.scale) % 10 - 4;
            if (a[0] + a[2] < 2 * wx - 1.e-13 || a[1] + a[3] < 2 * wy - 1.e-13)
                continue;
            Values<6> xs, ys;
            if (!axis(wx, 0, a, xs) || !axis(wy, 1, a, ys))
                continue;
            bool shared = a[0] > h.mincap[0] && a[1] > h.mincap[1] && a[2] > h.mincap[2] &&
                          a[3] > h.mincap[3];
            if (shared) {
                if (!h.ready) {
                    h.center = Choices{};
                    for (int u = 0; u < xs.k; u++)
                        if (xs[u] >= h.static_lo[0] && xs[u] <= h.static_hi[0])
                            for (int v0 = 0; v0 < ys.k; v0++)
                                if (ys[v0] >= h.static_lo[1] && ys[v0] <= h.static_hi[1])
                                    work(h, m, i, xs[u], ys[v0], h.center);
                    h.ready = true;
                }
                auto merge = [](Pick &p, const Pick &t) {
                    if (t.score > 0)
                        p.put(t.score, t.d);
                };
                merge(z.m4, h.center.m4);
                merge(z.m5, h.center.m5);
                merge(z.m6, h.center.m6);
                merge(z.m7, h.center.m7);
                merge(z.c9, h.center.c9);
                merge(z.c7, h.center.c7);
                merge(z.c8, h.center.c8);
            }
            for (int s = 0; s < xs.k; s++)
                for (int j2 = 0; j2 < ys.k; j2++) {
                    double x = xs[s], y = ys[j2];
                    if (shared && x >= h.static_lo[0] && x <= h.static_hi[0] &&
                        y >= h.static_lo[1] && y <= h.static_hi[1])
                        continue;
                    work(h, m, i, x, y, z);
                }
        }
    }

    D sequential(const D &a) {
        Pick p;
        for (int i = 0; i < 8; i++) {
            Pick z = p;
            for (int j = 0; j < 4; j++) {
                D d = p.d;
                for (int k = 0; k < 10; k++) {
                    double x = k < 6 ? expert[k][j] : (k < 8 ? vis[k - 6][j] : quant[k][j]);
                    d[j] = max(-.49, min(x, a[j]));
                    z.put(eval(d).u, d);
                }
            }
            if (z.score <= p.score + xi)
                break;
            p = z;
        }
        return p.d;
    }
    void finish(const D &a, D p[], D *opts) {
        Pick dec[24];
        int ks[2] = {theta, neutral};
        for (int i = 0; i < 10; i++) {
            D d = i < 9 ? p[i] : project(gate, a);
            Eval &e = eval(d);
            double x[14];
            features(d, e.g, area(d), x);
            M z = adj(w10, x);
            for (int j = 0; j < 3; j++)
                z[j] += e.g[j];
            for (int h = 0; h < (opts ? 24 : 2); h++) {
                int j = opts ? h : ks[h];
                dec[j].put(dot(lam[j], z) - e.p - (j >= 16 ? .01 * e.risk : 0.), d);
            }
        }
        if (opts)
            for (int i = 0; i < 24; i++)
                opts[i] = dec[i].d;
        p[9] = dec[theta].d;
        p[19] = dec[neutral].d;
    }
    void run(const double *A, double *out, double *options) {
        D occmax = {};
        for (int j = 0; j < 4; j++) {
            occmax[j] = quant[7][j];
            for (int i = 0; i < 5; i++)
                occmax[j] = max(occmax[j], expert[i][j]);
        }
        init_shape();
        bool shared = false;
        D full{};
        D combmax = {};
        for (int j = 0; j < 4; j++)
            for (int i = 0; i < 5; i++)
                combmax[j] = max(combmax[j], abs(expert[i][j]));
        Choices combo0;
        bool solved = false;
        D seqmax = {};
        for (int j = 0; j < 4; j++)
            seqmax[j] = max({combmax[j], gate[j], vis[0][j], vis[1][j], quant[9][j]});
        D seq0;
        bool seqdone = false;
        for (int h = 0; h < k; h++) {
            D a = read4(A + h * 4), p[20], op[24];
            bool fits = true;
            for (int j = 0; j < 4; j++)
                if (a[j] < occmax[j])
                    fits = false;
            if (fits && shared)
                p[2] = full;
            else {
                p[2] = occupancy(a);
                if (fits) {
                    full = p[2];
                    shared = true;
                }
            }
            Choices z;
            bool cfit = true, sfit = true;
            for (int j = 0; j < 4; j++) {
                if (a[j] < combmax[j])
                    cfit = false;
                if (a[j] < seqmax[j])
                    sfit = false;
            }
            if (cfit && solved)
                z = combo0;
            else {
                combo(a, z, 1);
                combo(a, z, -1);
                if (cfit) {
                    combo0 = z;
                    solved = true;
                }
            }
            exchange(a, z);
            p[0] = z.m1.d;
            p[1] = z.m2.d;
            p[3] = z.m4.d;
            p[4] = z.m5.d;
            p[5] = z.m6.d;
            p[6] = z.m7.d;
            p[10] = project(expert[best], a);
            Pick w;
            for (int i = 0; i < 5; i++) {
                D d = project(expert[i], a);
                w.put(eval(d).u, d);
            }
            p[11] = w.d;
            for (auto x : {mix, winner, gate}) {
                D d = project(x, a);
                w.put(eval(d).u, d);
            }
            p[7] = w.d;
            if (sfit && seqdone)
                p[8] = seq0;
            else {
                p[8] = sequential(a);
                if (sfit) {
                    seq0 = p[8];
                    seqdone = true;
                }
            }
            p[12] = project(avg, a);
            p[13] = project(med, a);
            p[14] = project(read4(head + 20), a);
            D rr = read4(head + 24);
            for (int j = 0; j < 4; j++)
                rr[j] *= 1. - .6 * q[j];
            p[15] = project(rr, a);
            p[16] = z.c7.d;
            p[17] = z.c8.d;
            p[18] = z.c9.d;
            finish(a, p, options ? op : nullptr);
            for (int i = 0; i < 20; i++) {
                D d = project(p[i], a);
                copy(d.begin(), d.end(), out + (h * 20 + i) * 4);
            }
            if (options)
                for (int i = 0; i < 24; i++) {
                    D d = project(op[i], a);
                    copy(d.begin(), d.end(), options + (h * 24 + i) * 4);
                }
        }
    }
};
API void ld_run(int n, int k, int S, int threads, const double *Y, const double *A, const double *C,
                const double *F, const double *K, double *out, double *opt, double *ex) {
#pragma omp parallel num_threads(threads)
    {
        Owner *obj = new Owner;
        obj->n = S;
        obj->k = k;
#pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < n; i++) {
            obj->prep(Y + 4 * S * i, C + 160 * i, F + i * 202, K);
            obj->run(A + 4 * k * i, out + 80 * k * i, opt ? opt + 96 * k * i : nullptr);
            if (ex)
                for (int j = 0; j < 4; j++)
                    copy(obj->expert[j + 1].begin(), obj->expert[j + 1].end(), ex + i * 16 + j * 4);
        }
        delete obj;
    }
}
