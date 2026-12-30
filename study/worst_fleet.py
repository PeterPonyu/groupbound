"""Search for the fleet on which the site limit is wrong most often.   python study/worst_fleet.py SPREAD SITES TRIALS OUT.json

For a number c of failures let alpha be the limit. Over all fleets with mean alpha and relative spread at most SPREAD the program looks for the largest P(at most c failures),
first among fleets with two and three kinds of sites on a grid, then by local steps from the best 40, finally with four kinds.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binom

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import groupbound as S  # noqa: E402

COUNTS = (0, 1, 2, 3, 5, 10, 20, 40)


def few(c, trials, sites, points, weights):
    """P(at most c failures); points and weights: populations x kinds"""
    j = np.arange(c + 1)
    one = np.einsum('rk,rkj->rj', weights, binom.pmf(j[None, None], trials, np.clip(points, 0, 1)[..., None]))
    out, power, n = None, one, sites                                             # the law of the sum by repeated squaring, cut off above c
    mix = lambda a, b: np.stack([(a[:, :i + 1] * b[:, i::-1]).sum(1) for i in range(c + 1)], 1)
    while n:
        if n & 1:
            out = power if out is None else mix(out, power)
        n >>= 1
        if n:
            power = mix(power, power)
    return out.sum(1)


def three(a, b, d, var):
    """weights of the points a < b < d (mean 1) with exactly this variance; not usable where one is negative"""
    m2 = 1 + var
    wa = (m2 - (b + d) + b * d) / ((a - b) * (a - d))
    wb = (m2 - (a + d) + a * d) / ((b - a) * (b - d))
    return np.stack([wa, wb, 1 - wa - wb], 1)


def search(c, alpha, trials, sites, k, rng):
    top = 1 / alpha
    k = min(k, math.sqrt((1 - alpha) / alpha))
    best, who = 0.0, None

    def take(p, w):
        nonlocal best, who
        ok = (w >= -1e-12).all(1) & (p >= 0).all(1) & (p <= top).all(1)
        if not ok.any():
            return np.zeros(0), p[:0], w[:0]
        p, w = p[ok], np.clip(w[ok], 0, 1)
        v = np.concatenate([few(c, trials, sites, p[i:i + 4000] * alpha, w[i:i + 4000]) for i in range(0, len(p), 4000)])
        i = int(v.argmax())
        if v[i] > best:
            best, who = float(v[i]), dict(sites=[round(float(x), 5) for x in p[i]], shares=[round(float(x), 5) for x in w[i]])
        return v, p, w
    for part in (1, .9, .75, .5, .25):                                           # two kinds, this part of the allowed variance
        s = k * math.sqrt(part)
        pi = np.linspace(.002, .998, 1500)                                      # share of the worse sites
        lowest = 1 - s * np.sqrt(pi / (1 - pi))
        take(np.stack([lowest, 1 + s * np.sqrt((1 - pi) / pi)], 1), np.stack([1 - pi, pi], 1))
    a, b, d = [q.ravel() for q in np.meshgrid(np.r_[0, np.geomspace(.01, .99, 24)], np.geomspace(.02, 4 * (1 + k * k), 40), np.geomspace(.6, max(20 * (1 + k * k), 2), 44), indexing='ij')]
    i = (a < b * .999) & (b < d * .999)
    p = np.stack([a, b, d], 1)[i]
    v, p, w = take(p, three(p[:, 0], p[:, 1], p[:, 2], k * k))
    if len(v):
        start = p[np.argsort(-v)[:40]]
        for size in (.2, .1, .05, .02, .01, .004):                               # local steps
            for _ in range(6):
                q = np.repeat(start, 40, 0)
                q = np.sort(np.abs(q * np.exp(rng.normal(0, size, q.shape)) + (rng.random(q.shape) < .1) * rng.normal(0, size / 3, q.shape)), 1)
                v, q, w = take(np.concatenate([start, q]), three(*np.concatenate([start, q]).T, k * k))
                start = q[np.argsort(-v)[:40]]
    for _ in range(6):                                                           # four kinds: random points and weights, scaled to the mean and the spread
        x, w = rng.gamma(rng.choice([.2, .5, 1, 3], (20000, 1)), 1, (20000, 4)), rng.dirichlet([.5] * 4, 20000)
        x *= rng.random((20000, 4)) > .25
        m = (w * x).sum(1, keepdims=True)
        good = m[:, 0] > 1e-9
        x, w = x[good] / m[good], w[good]
        sd = np.sqrt((w * (x - 1)**2).sum(1, keepdims=True))
        x = 1 + (x - 1) * np.minimum(k / np.maximum(sd, 1e-12), 1)
        take(x, w)
    return best, who


if __name__ == '__main__':
    k, sites, trials, out = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    rng, rows = np.random.default_rng(int(1000 * k) + sites * 7 + trials), []
    for c in COUNTS:
        alpha = S.limit(c, trials, sites, k)
        if alpha >= 1:
            continue
        got, who = search(c, alpha, trials, sites, k, rng)
        q = 1 / (1 + min(k * k, (1 - alpha) / alpha))
        many = np.arange(sites + 1)
        half = float((binom.pmf(many, sites, q) * binom.cdf(c, many * trials, min(alpha / q, 1))).sum())
        rows.append(dict(failures=c, limit=alpha, largest=got, population=who, perfect_and_equal=half))
        print(k, sites, trials, c, 'limit * trials', round(alpha * trials * sites, 3), 'largest error', round(got, 5), 'perfect and equal sites', round(half, 5), who, flush=True)
    out.write_text(json.dumps(dict(spread=k, sites=sites, trials=trials, rows=rows)))
