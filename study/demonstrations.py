"""Demonstrations on a fleet whose mean is known: how often is a limit wrong, and what does it certify?   python study/demonstrations.py FLEETS NAME OUT.json

A demonstration visits G sites, drawn at random from the fleet, and makes m trials at each. A site fails a trial with the share of failed trials that is on record for it; for the
failure modes of nuclear plants the probability is drawn from the published distribution between plants. The mean mu over the fleet is therefore known. Every method gets the same
results and states an upper limit with confidence 0.95. The limit is wrong if it lies below mu.
The number of sites and the trials per site (given by the failures that an average site has in them) run over a grid; "measured" means that the loss of a site is known without
trial noise. The site limit takes the spread of the fleet, rounded up to a tenth, as its cap, and once more 0.5, 0.75, 1, 1.5 and 2 times the spread.
FLEETS: folder with fleets.json and fleets.npz. NAME: a fleet, or mode:CODE for a failure mode.
"""
import json
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import limits as L  # noqa: E402
import groupbound as S  # noqa: E402

SITES, EXPECTED = (3, 5, 8, 12, 20, 30, 50, 100), (.1, .3, 1, 3, 10)
DRAWS, BAYES, BOOT = 20000, 8000, 4000
LEVELS = (1.5, 2, 3, 5, 10)
SHARE = (.5, .75, 1, 1.5, 2)                                                    # the cap as a multiple of the spread of the fleet


def table(cmax, trials, sites, k):
    """the site limit for 0 ... cmax failures; every count up to 12, then interpolated on a logarithmic grid"""
    c, v = np.unique(np.r_[np.arange(min(cmax, 8) + 1), np.round(np.geomspace(8, max(cmax, 9), 14))]).astype(int), []
    for i, q in enumerate(c):
        near = v[-1] * ((q + 1) / (c[i - 1] + 1))**.9 if i and v[-1] < .5 else None
        v.append(S.limit(int(q), trials, sites, k, near=near))
    every = np.arange(cmax + 1)
    return np.minimum(np.exp(np.interp(np.log(every + 2), np.log(c + 2), np.log(v))), 1)


def summary(u, mu):
    r = u / mu
    return dict(wrong=float((r < 1 - 1e-9).mean()), median=float(np.median(r)), low=float(np.quantile(r, .1)), high=float(np.quantile(r, .9)),
                shown=[float((r <= q).mean()) for q in LEVELS], none=float((u >= 1 - 1e-9).mean()), draws=len(u))


def main():
    folder, name, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    if out.exists():
        return
    index, t0 = json.loads((folder / 'fleets.json').read_text()), time.time()
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    if name.startswith('mode:'):                                                 # a failure mode: beta distribution between plants
        row = next(r for r in index['components'] if r['code'] == name[5:] and r['fit'] == 'EB/PL/KS')
        a, b = row['a'], row['b']                                                # per demand: beta(a, b); per hour: gamma with shape a and b hours
        mu, spread = (a / (a + b), math.sqrt(b / (a * (a + b + 1)))) if row['law'] == 'Beta' else (a / b, 1 / math.sqrt(a))
        share, draw = None, (lambda size: rng.beta(a, b, size)) if row['law'] == 'Beta' else (lambda size: np.minimum(rng.gamma(a, 1 / b, size), 1))
    else:
        z = np.load(folder / 'fleets.npz')
        share = z[name + ':f'] / z[name + ':n']
        mu, spread = float(share.mean()), float(share.std() / share.mean())
    own = math.ceil(10 * spread - 1e-9) / 10                                     # the cap: the spread of the fleet, rounded up to a tenth
    result = dict(name=name, mean=mu, spread=spread, cap=own, levels=LEVELS, designs=[])
    for sites in SITES:
        pick = rng.integers(0, len(share), (DRAWS, sites)) if share is not None else None
        p = share[pick] if share is not None else draw((DRAWS, sites))
        done = set()
        for expected in EXPECTED + ('measured',):
            if expected == 'measured':
                got = dict(site=L.np.minimum(p.mean(1) * S.factor(sites, own), 1), t=L.t_limit(p))
                got['bootstrap'], got['bca'] = L.bootstrap(p[:BOOT], rng)
                got['estimated'] = np.minimum(p.mean(1) * factor_of(p.std(1, ddof=1) / np.maximum(p.mean(1), 1e-300), sites), 1)
                got.update(hoeffding=L.hoeffding(p), bernstein=L.empirical_bernstein(p), betting=L.betting(p[:BAYES], grid_of(mu)))
                for s in SHARE:
                    got[f'cap {s}'] = np.minimum(p.mean(1) * S.factor(sites, s * spread), 1)
                result['designs'].append(dict(sites=sites, trials=None, expected='measured', methods={k: summary(v, mu) for k, v in got.items()}))
                continue
            m = max(1, round(expected / mu))
            if m in done:
                continue
            done.add(m)
            f = rng.binomial(m, p)
            n, x, total = np.full_like(f, m), f / m, f.sum(1)
            top = int(total.max())
            got = dict(site=table(top, m, sites, own)[total], pooled=L.pooled(f, n), t=L.t_limit(x), design=L.design_effect(x, n))
            got['bootstrap'], got['bca'] = L.bootstrap(x[:BOOT], rng)
            values = np.arange(f.max() + 1)
            model = L.BetaBinomial(values, np.full(len(values), m), mu)
            got['ratio'], got['bayes'] = model.limits(f[:BAYES])
            for s in SHARE:
                got[f'cap {s}'] = table(top, m, sites, s * spread)[total]
            result['designs'].append(dict(sites=sites, trials=m, expected=expected, none=float((total == 0).mean()), methods={k: summary(v, mu) for k, v in got.items()}))
    result['seconds'] = round(time.time() - t0, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    w = [d['methods'] for d in result['designs'] if d['sites'] <= 20 and d['sites'] >= 5]
    print(name, 'mean', round(mu, 5), 'spread', round(spread, 2), 'largest share wrong, 5 to 20 sites:', {k: round(max(q[k]['wrong'] for q in w if k in q), 3) for k in ('site', 'pooled', 't', 'design', 'bootstrap', 'bca', 'ratio', 'bayes', 'estimated')}, result['seconds'], 's', flush=True)


def grid_of(mu):
    low, high = mu / 20, min(.97, max(.6, 1.2 * mu))
    return np.r_[np.geomspace(low, mu, 60), np.geomspace(mu, high, 61)[1:]]


def factor_of(k, sites):
    """the factor for spreads that were estimated from the sample"""
    grid = np.r_[np.linspace(0, 3, 41), np.linspace(3.2, 6, 8)]
    v = np.array([min(S.factor(sites, q), 1e9) for q in grid])
    return np.exp(np.interp(np.minimum(k, 6), grid, np.log(v)))


if __name__ == '__main__':
    main()
