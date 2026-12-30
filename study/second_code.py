"""The site limit and ten demonstrations once more, by other code: the distributions of SciPy, every t of a long list, bisection in exact steps.

    python study/second_code.py limits                    60 random limits and 16 factors against the module
    python study/second_code.py draws FLEETS RESULTS      ten demonstrations against RESULTS/demonstrations
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent


def chance(c, alpha, m, G, k):
    """smallest value of E phi_t(F) / phi_t(c) in the population with a share k2/(1+k2) of perfect sites"""
    k2 = min(k * k, (1 - alpha) / alpha)
    q, share = min(alpha * (1 + k2), 1.), 1 / (1 + k2)
    ts = np.unique(np.r_[np.arange(c + 1, c + 260), np.round(np.geomspace(c + 260, c + 60000, 260))]).astype(int)
    total = np.zeros(len(ts))
    for n in range(G + 1):
        w = stats.binom.pmf(n, G, share)
        if w < 1e-16:
            continue
        N = n * m
        if N == 0:
            total += w * (ts + 1.) * ts / 2
            continue
        # E (t-F+1)(t-F)/2 over F <= t from the first two partial moments of the binomial distribution
        p0 = stats.binom.cdf(ts, N, q)
        p1 = N * q * stats.binom.cdf(ts - 1, N - 1, q) if N > 0 else 0
        p2 = N * (N - 1) * q * q * stats.binom.cdf(ts - 2, N - 2, q) if N > 1 else 0             # E F(F-1)
        total += w * ((ts + 1.) * ts * p0 - (2. * ts + 1) * p1 + p2 + p1) / 2
    d = (ts - c).astype(float)
    return float((total / (d * (d + 1) / 2)).min())


def limit(c, m, G, k, delta=.05):
    lo, hi = max(c, .001) / (G * m), 1 - 1e-12
    if chance(c, hi, m, G, k) > delta:
        return 1.
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if chance(c, mid, m, G, k) > delta else (lo, mid)
        if hi / lo < 1 + 1e-7:
            break
    return hi


def factor(G, k, delta=.05):
    """for measured losses: the smallest sum that the worst population stays above, by a fine search over t"""
    share, y = 1 / (1 + k * k), 1 + k * k
    n, w = np.arange(G + 1), stats.binom.pmf(np.arange(G + 1), G, share)
    t = np.r_[np.linspace(1e-6, 3, 6000), np.linspace(3, G * 1.5 + 5, 6000)]

    def value(s):
        return float(min((w[None] * np.maximum(s + t[i:i + 2000, None] - n[None], 0)**2).sum(1).__truediv__(t[i:i + 2000]**2).min() for i in range(0, len(t), 2000)))
    if w[0] > delta:
        return math.inf
    lo, hi = 0., G * share
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if value(mid) <= delta else (lo, mid)
    return G / (lo * y)


if __name__ == '__main__':
    sys.path.insert(0, str(HERE.parent))
    import groupbound as S
    if sys.argv[1] == 'limits':
        rng, far = np.random.default_rng(77), []
        for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 60):
            G, k, m = int(rng.choice([3, 5, 8, 12, 20, 30, 50, 100])), round(float(rng.uniform(.1, 2.6)), 1), int(np.exp(rng.uniform(1, 11)))
            c = int(np.exp(rng.uniform(0, 5))) - 1
            a, b = S.limit(c, m, G, k), limit(c, m, G, k)
            far.append(abs(a / b - 1))
            if far[-1] > 1e-5:
                print('differs', c, m, G, k, a, b)
        print(len(far), 'limits for counts, largest relative difference', max(far))
        far = [abs(S.factor(G, k) / factor(G, k) - 1) for G in (5, 12, 30, 100) for k in (.3, .8, 1.3, 2.1) if S.shrink(G, k) > 0]
        print(len(far), 'factors, largest relative difference', max(far))
    else:
        z, res = np.load(Path(sys.argv[2]) / 'fleets.npz'), Path(sys.argv[3])
        rng = np.random.default_rng(2027)
        for name, G, e in (('elevators-2025', 12, 3), ('cards-2016', 20, 1), ('rockets-1990', 8, 3), ('power-2005', 30, .3), ('airports-2024', 12, 10), ('escalators-2022', 50, 1), ('aircraft-2024', 5, 10), ('elevators-2017', 100, .3),
                           ('power-2022', 20, 3), ('cards-2018', 8, 10)):
            f = res / f'demonstrations/{name}.json'
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            d = next(q for q in r['designs'] if q['sites'] == G and q['expected'] == e)
            share, m = z[name + ':f'] / z[name + ':n'], d['trials']
            p = rng.choice(share, (6000, G))
            fails = (rng.random((6000, G)) < 0).astype(int) + stats.binom.ppf(rng.random((6000, G)), m, p).astype(int)
            tot, mu = fails.sum(1), share.mean()
            cap = r['cap']
            # wrong means: the limit lies below the mean; the limit rises with the count, so the count up to which it does is enough
            c = -1
            while c < tot.max() and limit(c + 1, m, G, cap) < mu * (1 - 1e-9):
                c += 1
            up = stats.beta.ppf(.95, tot + 1, G * m - tot)
            x = fails / m
            t = x.mean(1) + stats.t.ppf(.95, G - 1) * x.std(1, ddof=1) / math.sqrt(G)
            print('%-16s %3d sites %6d trials | site %.4f, here %.4f | pooled %.3f, here %.3f | t %.3f, here %.3f' % (name, G, m, d['methods']['site']['wrong'], (tot <= c).mean(), d['methods']['pooled']['wrong'], (up < mu).mean(),
                                                                                                                       d['methods']['t']['wrong'], (t < mu).mean()))
