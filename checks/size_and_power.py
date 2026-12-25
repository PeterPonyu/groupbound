#!/usr/bin/env python3
"""Size and power of every test at laws of the class itself: means at or above alpha for the size, means at or below alpha minus the
stated margin for the power, variance up to the cap at that mean, two and three atoms in [0,1]. All counts
are enumerated, so each probability is exact up to rounding. A search over laws tries to break the size delta and the power 1/2.
Writes records/size_and_power.json.   Usage: python -B checks/size_and_power.py [designs] [seed]"""
import json, math, os, sys
import numpy as np
from scipy.special import gammaln
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NDES = int(sys.argv[1]) if len(sys.argv) > 1 else 40
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
rng, LN2, E, cache = np.random.default_rng(SEED), math.log(2), 1e-12, {}
MASSES = np.concatenate([10**np.linspace(-6, -.01, 40), 1 - 10**np.linspace(-6, -.3, 40)])


def counts(G):
    if G not in cache:
        a, b = np.meshgrid(np.arange(G + 1), np.arange(G + 1), indexing="ij")
        k = a + b <= G
        n = np.stack([a[k], b[k], G - a[k] - b[k]])
        cache[G] = n, gammaln(G + 1) - gammaln(n + 1).sum(0)
    return cache[G]


def certified(G, atoms, p, test):
    n, c = counts(G)
    logs = np.where(n > 0, n*np.log(np.maximum(p, 1e-320))[:, None], 0).sum(0)
    return float((np.exp(c + logs)*test(n, atoms[:, None])).sum())


def two(m, V, h):
    """two atoms with mean m, upper mass h and the largest variance up to V that fits into [0,1]"""
    s = min(math.sqrt(V/(h*(1 - h))), m/h, (1 - m)/(1 - h))
    return np.array([m - h*s, m + (1 - h)*s, m]).clip(0, 1), np.array([1 - h, h, 0.])


def three(m, V, z):
    y, p = 1/(1 + np.exp(-z[:3])), np.exp(z[3:6] - z[3:6].max())
    p /= p.sum()
    mu = p @ y
    y = y*m/mu if mu > m else 1 - (1 - y)*(1 - m)/(1 - mu)
    var = p @ (y - m)**2
    return (m + (y - m)*min(1, math.sqrt(V/var) if var > 0 else 1)).clip(0, 1), p


def tests(a, rho, G, d):
    """name -> (margin, function of the counts n and the atoms y that returns the probability of a certificate)"""
    v, L = rho*a*(1 - a), math.log(1/d)
    lam, x, s = L/G, math.expm1((L - LN2)/G), math.sqrt(v/G)
    T = {}
    if lam < 3:
        c = lam/3; b0 = math.sqrt(2*v*lam) + s; t = .5*math.sqrt(v*(1 - c)/c); M = (b0 + t)/(1 - c); m0 = math.sqrt(2*v*lam) + c*M
        T["Test 1"] = (math.sqrt(v*lam)*((math.sqrt(2) + L**-.5)/(1 - lam/3) + 1/math.sqrt(3 - lam)), lambda n, y, M=M, m0=m0: (n*np.minimum(a - y, M)).sum(0) >= G*m0 - E)
    j = int(G//(lam/LN2 + 2))
    A, B = (math.sqrt(4*math.exp(lam) - 1), math.sqrt(G/j - 1)) if j else (math.sqrt(math.expm1(lam)), (2**(1/G) - 1)**-.5)
    assert A + B <= math.sqrt(4*math.exp(lam) - 1) + math.sqrt(2*lam/LN2 + 3)
    T["Test 2, j >= 1" if j else "Test 2, j = 0"] = (math.sqrt(v)*(A + B), lambda n, y: (n*(y > a - A*math.sqrt(v) + E)).sum(0) <= j)
    m3 = math.sqrt(2*v*lam) + a*lam/3
    T["Test 3"] = (m3 + s, lambda n, y: (n*(a - y)).sum(0) >= G*m3 - E)
    T["(M)"] = (s*(math.sqrt(1/d - 1) + 1), lambda n, y: (n*y).sum(0) <= G*(a - s*math.sqrt(1/d - 1)) + E)
    if L + LN2 < G:
        mu = (L + LN2)/G; eta = 2*math.sqrt(mu/(1 - mu)); k = eta/2/(1 + eta*eta/4)/math.sqrt(v); D = eta*math.sqrt(v)
        psi = lambda u: np.sign(u)*np.log1p(np.abs(u) + u*u/2)
        T["(C)"] = (D, lambda n, y: (n*psi(k*(a - D/2 - y))).sum(0) >= .5*(L - LN2) - E)
    u = np.exp(np.linspace(-3, 12, 400)); h = (1 + u)*np.log1p(u) - u; b = 1 + u*np.sqrt(L/h); q = np.sqrt(h/L) - b/G
    if (q > 0).any():
        N = np.where(q > 0, b + 1/(4*np.where(q > 0, q, 1)), np.inf); i = int(np.argmin(N)); tau = math.sqrt(v*h[i]/lam)
        T["(B)"] = (N[i]*s, lambda n, y, tau=tau, r=G*u[i]*v/tau: (n*np.minimum(a - y, tau)).sum(0) >= r - E)
    c = np.exp(np.linspace(-3, 3, 400)); M2 = L + 2*c*c + 2.5*c; q = 1 - 4*M2/(3*G)
    if (q > 0).any():
        N = np.where(q > 0, M2/c/(1 + np.sqrt(np.where(q > 0, q, 1))), np.inf); i = int(np.argmin(N)); DS, cc = N[i]*s, c[i]
        def onesided(n, y, k=cc/math.sqrt(G*v), r=2/3*cc*cc + 2.5*cc):
            w = np.minimum(k*(y - a + DS), .75)
            return (n*-np.log(1 - 2*w + 4/3*w*w)).sum(0) <= r + E
        T["(S)"] = (DS, onesided)
    r = x**(-1/3)
    if r <= 2**(1/G) - 1:
        g, Aq = .5*(1 + r)**G, math.sqrt(x + r*(1 + x))
        T["randomised largest mean"] = (math.sqrt(v)*(Aq + r**-.5), lambda n, y: g*((n*(y > a - Aq*math.sqrt(v) + E)).sum(0) == 0))
    y0 = math.sqrt(v*math.expm1(lam))
    T["deterministic largest mean"] = (y0 + math.sqrt(v)*(2**(1/G) - 1)**-.5, lambda n, y: (n*(y > a - y0 + E)).sum(0) == 0)
    if v*x <= a*a:
        T["all losses zero"] = (a, lambda n, y: .5*((n*(y > E)).sum(0) == 0))
    if G > 1:
        L2 = L + LN2
        def bernstein(n, y):
            mean = (n*y).sum(0)/G
            return mean + np.sqrt(2*(n*(y - mean)**2).sum(0)/(G - 1)*L2/G) + 7*L2/(3*(G - 1)) < a + E
        T["empirical Bernstein"] = (math.sqrt(3*v/G) + math.sqrt(8*v*L2/G) + 7*L2/(3*(G - 1)), bernstein)
    return T


def worst(G, rho, means, test, sign):
    """largest value of sign*P(certificate) over laws with a mean in the given range [lo, hi], variance up to the cap"""
    lo, hi, near = means
    f = lambda y, p: sign*certified(G, y, p, test)
    best = [(f(*two(m, rho*m*(1 - m), h)), None) for m in (near, .7*near + .3*(lo + hi)/2) for h in MASSES if 0 < m < 1]
    def g(z):
        m = near + (lo + hi - 2*near)*(1 - math.exp(-max(z[6], 0)))
        return f(*three(m, rho*m*(1 - m), z)) if 0 < m < 1 else -9
    n = len(best) + 100
    zs = [np.concatenate([rng.normal(0, 4, 3), rng.normal(0, 3, 3), [rng.normal(-.5, 1)]]) for _ in range(100)]
    top = sorted(((g(z), k) for k, z in enumerate(zs)), reverse=True)[:3]
    for q, k in top:
        z, step = zs[k], .8
        for _ in range(120):
            t = z + rng.normal(0, step, 7)*(rng.random(7) < .5); r = g(t); n += 1
            z, q, step = (t, r, step) if r > q else (z, q, step*.985)
        best.append((q, None))
    return max(b[0] for b in best), n


out, laws = {}, 0
for _ in range(NDES):
    G = int(rng.choice([1, 2, 3, 4, 5, 6, 8, 10, 13, 20, 30, 45], p=[.1, .1, .15, .1, .1, .1, .1, .05, .05, .05, .05, .05]))
    d = [.1, max(1e-30, min(.1, math.exp(-1.75*G))), 10**-rng.uniform(1, 7)][rng.choice(3, p=[.35, .15, .5])]
    a = .5 if rng.random() < .3 else .5*10**rng.uniform(-2, 0)
    rho = 1. if rng.random() < .1 else min(1., a/((1 - a)*math.expm1((-math.log(2*d))/G))*10**rng.uniform(-3.5, 0))
    for name, (margin, test) in tests(a, rho, G, d).items():
        o = out.setdefault(name, dict(designs=0, with_power=0, size_over_delta=0., power=1.))
        q, n = worst(G, rho, (a, 1., a), test, 1); laws += n
        o["designs"] += 1; o["size_over_delta"] = max(o["size_over_delta"], q/d)
        if margin <= a:
            if a - margin < 1e-9:                      # the only law with mean 0 is the point mass at 0
                q, n = -certified(G, np.zeros(3), np.array([1., 0., 0.]), test), 1
            else:
                q, n = worst(G, rho, (0., a - margin, a - margin), test, -1)
            laws += n
            o["with_power"] += 1; o["power"] = min(o["power"], -q)
bad = [k for k, o in out.items() if o["size_over_delta"] > 1 + 1e-7 or o["power"] < .5 - 1e-7]
json.dump(dict(seed=SEED, designs=NDES, laws=laws, failures=bad, tests=out), open(os.path.join(ROOT, "records", "size_and_power.json"), "w"), indent=1)
for k in sorted(out):
    print(f"{'FAIL' if k in bad else 'ok  '} {k:27s} largest size/delta {out[k]['size_over_delta']:.6f}   smallest power {out[k]['power']:.6f}   designs {out[k]['designs']}, {out[k]['with_power']} with margin <= alpha")
print(laws, "laws;", "FAIL" if bad else "PASS")
sys.exit(bool(bad))
