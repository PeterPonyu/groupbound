#!/usr/bin/env python3
"""Best lower bound and best proved upper bound on the smallest certifiable margin at practical levels.

Lower bound: the larger of two. (1) Two common points: for every p0 the pair P0 = (1-p0) d_a + p0 d_{a+w}, P1 = (1-p1) d_a + p1 d_{a+w},
with the largest admissible spread w and the smallest p1 at which the most powerful randomised level-delta test has power 1/2.
(2) A rare cluster on either side: the null law has a rare bad cluster, the alternative a rare good one, and they share one point.
Upper bound: the smallest of the proved margins (each formula is valid at every tuning value).
Writes records/practical_levels.json.   Usage: python -I -B checks/practical_levels.py
"""
import json, math, os
import numpy as np
from scipy.stats import beta, binom

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LN2 = math.log(2)
ALPHAS = [.05, .1, .25, .5]
RHOS = [.01, .02, .05, .1, .2, .5]
GS = [5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000]
DELTAS = [.1, .05, .01, .001]


def p1_star(G, d, p0):
    """largest p1 at which the most powerful level-d test of p0 against p1 < p0 has power >= 1/2 (0 if none)"""
    p0 = np.asarray(p0, float)
    k = binom.ppf(d, G, p0).astype(int)              # smallest k with F(k) >= d
    Fk = binom.cdf(k, G, p0)
    k0 = np.where(Fk <= d, k, k - 1)                 # always rejected: counts <= k0
    F0 = np.where(k0 >= 0, binom.cdf(k0, G, p0), 0.)
    f1 = binom.pmf(k0 + 1, G, p0)
    gam = np.clip((d - F0)/np.where(f1 > 0, f1, 1), 0, 1)

    def power(p1):
        return np.where(k0 >= 0, binom.cdf(k0, G, p1), 0.) + gam*binom.pmf(k0 + 1, G, p1)
    lo, hi = np.zeros_like(p0), p0.copy()
    none = power(lo) < .5
    for _ in range(60):
        mid = (lo + hi)/2
        ok = power(mid) >= .5
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    return np.where(none, 0., hi)


def two_point(G, d, a, rho, p0, p1):
    v = rho*a*(1 - a)
    w = np.minimum(np.sqrt(v/(p0*(1 - p0))), np.minimum((1 - a)/(1 - p0), a/p0))

    def ok(w):
        r = a - (p0 - p1)*w
        return p1*(1 - p1)*w*w <= rho*r*(1 - r)*(1 + 1e-13)
    good = ok(w)
    lo, hi = np.zeros_like(w), w.copy()
    for _ in range(60):
        mid = (lo + hi)/2
        g = ok(mid)
        lo, hi = np.where(g, mid, lo), np.where(g, hi, mid)
    w = np.where(good, w, lo)
    return (p0 - p1)*w


def lower(G, d, designs):
    """designs: list of (alpha, rho). Returns the best two-point margin for each."""
    grid = np.unique(np.concatenate([np.exp(np.linspace(math.log(1e-4), math.log(.97), 420)), np.linspace(.02, .97, 200)]))
    p1 = p1_star(G, d, grid)
    out = []
    for a, rho in designs:
        m = two_point(G, d, a, rho, grid, p1)
        i = int(np.argmax(m))
        fine = np.linspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], 200)
        mf = two_point(G, d, a, rho, fine, p1_star(G, d, fine))
        out.append(float(max(m.max(), mf.max())))
    return out


def both_sides_at(G, d, a, rho, p):
    """alpha minus the mean of the alternative, for an array of p in [d, 1/2]: the null law has mass 1-h at c = a-t and mass h above a,
    the alternative mass 1-q at c and mass q at c-z. A sample that shows only c is certified with probability at most p = d/(1-h)^G."""
    v = rho*a*(1 - a)
    y = np.expm1(np.log(p/d)/G)
    t = np.minimum(np.sqrt(v*y), (1 - a)*y)
    q = -np.expm1(-np.log(2*(1 - p))/G)
    c = a - t
    # the largest z <= c with q(1-q)z^2 <= rho m(1-m) for the mean m = c-qz of the alternative
    A, E, C = q*(1 - q) + rho*q*q, rho*q*(1 - 2*c), -rho*c*(1 - c)
    z = np.where(A > 0, (-E + np.sqrt(np.maximum(E*E - 4*A*C, 0)))/np.where(A > 0, 2*A, 1), c)
    z = np.minimum(z, c)
    return np.where(c >= 0, t + q*z, 0.), dict(t=t, q=q, z=z)


def both_sides(G, d, a, rho):
    """the best of these bounds over p, and the numbers behind it"""
    grid = d + (.5 - d)*np.linspace(0, 1, 4001)
    i = int(np.argmax(both_sides_at(G, d, a, rho, grid)[0]))
    fine = np.linspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], 4001)
    m, w = both_sides_at(G, d, a, rho, fine)
    j = int(np.argmax(m))
    return float(m[j]), {k: float(x[j]) for k, x in w.items()} | {"p": float(fine[j])}


def golden(f, lo, hi, n=80):
    a, b = lo, hi
    for _ in range(n):
        x, y = a + .381966*(b - a), a + .618034*(b - a)
        if f(x) <= f(y):
            b = y
        else:
            a = x
    return f((a + b)/2)


def scan(f, lo, hi, n=120):
    t = np.linspace(lo, hi, n)
    y = [f(s) for s in t]
    i = int(np.argmin(y))
    return min(y[i], golden(f, t[max(i - 1, 0)], t[min(i + 1, n - 1)]))


def order_stat(G, d):
    """smallest a+b over the counting tests that certify iff at most j cluster means exceed the threshold"""
    j = np.arange(0, min(G, 400))
    # F_j(p) = P(Bin(G,p) <= j) = P(Beta(j+1, G-j) > p): p solves F = d, q solves F = 1/2
    p = beta.isf(d, j + 1, G - j)
    q = beta.isf(.5, j + 1, G - j)
    p = p*(1 + 1e-13)
    q = q*(1 - 1e-13)
    keep = p < 1
    p, q = p[keep], q[keep]
    return float(np.min(np.sqrt(p/(1 - p)) + np.sqrt((1 - q)/q)))


def upper(G, d, a, rho, os_val, bin_margin):
    v = rho*a*(1 - a)
    L = math.log(1/d)
    lam = L/G
    s = math.sqrt(v/G)
    c = {"all-zero": a, "Bernstein mean": math.sqrt(2*v*lam) + a*lam/3 + s,
         "Cantelli mean": s*(math.sqrt(1/d - 1) + 1), "order statistic": math.sqrt(v)*os_val, "binarised": bin_margin}
    mu = (L + LN2)/G
    if mu < 1:
        c["Catoni"] = 2*math.sqrt(v)*math.sqrt(mu/(1 - mu))

    def ben(t):
        u = math.exp(t)
        h = (1 + u)*math.log1p(u) - u
        b = u*math.sqrt(L/h) + 1
        q = math.sqrt(h/L) - b/G
        return s*(b + 1/(4*q)) if q > 0 else 1e9

    def inf(t):
        k = math.exp(t)
        M = L + 2*k*k + 2.5*k
        q = 1 - 4*M/(3*G)
        return s*M/k/(1 + math.sqrt(q)) if q > 0 else 1e9
    c["winsorised Bennett"] = scan(ben, -4, 20)
    c["influence function"] = scan(inf, -3, 3)
    k = min(c, key=c.get)
    return c[k], k


def main():
    rows = []
    for d in DELTAS:
        for G in GS:
            x = math.expm1((-math.log(2*d))/G)
            des = [(a, r) for a in ALPHAS for r in RHOS if r*(1 - a)*x <= a]
            if not des:
                continue
            osv = order_stat(G, d)
            pa = {a: float(p1_star(G, d, np.array([a]))[0]) for a in ALPHAS}
            for (a, r), tp in zip(des, lower(G, d, des)):
                v = r*a*(1 - a)
                B = -math.log(4*d)
                D1 = min(math.sqrt(v*x), (1 - a)*x)
                D = max(D1, math.sqrt(v*B/G))
                U, arm = upper(G, d, a, r, osv, a - pa[a])
                tp = max(tp, D)
                bs = both_sides(G, d, a, r)[0]
                lo = max(tp, bs)
                assert D <= lo*(1 + 1e-9) and lo <= U*(1 + 1e-9) and U <= 4*D, (G, d, a, r, D, tp, bs, U)
                rows.append(dict(alpha=a, rho=r, G=G, delta=d, branch="linear" if (1 - a)*x < math.sqrt(v*x) else "sqrt",
                                 D=D, two_point=tp, both_sides=bs, lower=lo, upper=U, test=arm, root=math.sqrt(v*x)))
    out = {"grid": {"alpha": ALPHAS, "rho": RHOS, "G": GS, "delta": DELTAS}, "n_grid_per_level": len(ALPHAS)*len(RHOS)*len(GS),
           "summary": {}, "rows": rows}
    for d in DELTAS:
        S = [o for o in rows if o["delta"] == d]
        q = np.array([o["upper"]/o["lower"] for o in S])
        e = np.array([o["lower"]/o["D"] for o in S])
        f = np.array([o["upper"]/o["D"] for o in S])
        w = max(S, key=lambda o: o["upper"]/o["lower"])
        out["summary"][str(d)] = dict(n=len(S), median=float(np.median(q)), q90=float(np.quantile(q, .9)), max=float(q.max()), min=float(q.min()),
                                      share_below_2=float(np.mean(q < 2)), lower_over_D_median=float(np.median(e)),
                                      lower_over_D_max=float(e.max()), upper_over_D_max=float(f.max()),
                                      worst=dict((k, w[k]) for k in ("alpha", "rho", "G", "test")))
    best = {}
    for r in RHOS:
        S = [o for o in rows if o["rho"] == r]
        best[str(r)] = {t: round(sum(o["test"] == t for o in S)/len(S), 4) for t in sorted({o["test"] for o in S})}
    out["best_test_share"] = {"all": {t: round(sum(o["test"] == t for o in rows)/len(rows), 4) for t in sorted({o["test"] for o in rows})},
                              "by_rho": best, "n_all": len(rows)}
    # the curves of the figure
    cur = []
    for d in (.05,):
        for G in sorted(set(int(round(g)) for g in np.exp(np.linspace(math.log(5), math.log(1000), 60)))):
            x = math.expm1(-math.log(2*d)/G)
            a, r = .25, .1
            v = r*a*(1 - a)
            if v*x > a*a:
                continue
            tp = max(lower(G, d, [(a, r)])[0], both_sides(G, d, a, r)[0])
            D = max(min(math.sqrt(v*x), (1 - a)*x), math.sqrt(v*(-math.log(4*d))/G))
            U, arm = upper(G, d, a, r, order_stat(G, d), a - float(p1_star(G, d, np.array([a]))[0]))
            cur.append(dict(G=G, D=D, lower=max(tp, D), upper=U, test=arm, rare=min(math.sqrt(v*x), (1 - a)*x),
                            shift=math.sqrt(v*(-math.log(4*d))/G)))
    out["curve_alpha0.25_rho0.1_delta0.05"] = cur
    json.dump(out, open(os.path.join(ROOT, "records", "practical_levels.json"), "w"), indent=0)
    for k, s in out["summary"].items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in s.items()})
    print(json.dumps(out["best_test_share"], indent=1))
    print(len(rows), "designs")


if __name__ == "__main__":
    main()
