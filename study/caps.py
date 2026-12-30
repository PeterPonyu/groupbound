"""Where a cap can come from, for measured losses.

    python study/caps.py known OUT.json                          factors and plans of the site limit and of the limit of Pinelis and Utev (Bates et al. 2021, Proposition 6) with the same cap
    python study/caps.py borrow OUT.json FLEETS PART PARTS       for each fleet: the 90% quantile of the spreads of all other kinds of fleets as its cap, every kind with the same weight
    python study/caps.py raise OUT.json FLEETS PART PARTS        caps of 0.5, 0.75 and 1 times the true spread, and the same caps raised to the spread of the sample if that is larger

The fleets are divided into PARTS parts; PART (0, 1, ...) says which one is computed.
"""
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import demonstrations as R  # noqa: E402
import groupbound as S  # noqa: E402

DRAWS, SITES, LEVELS = 20000, (5, 8, 12, 20, 30, 50, 100), (1.5, 2, 3, 5)


def known(sites, k, delta=S.DELTA):
    """factor for the average loss from exp(-G/(1 + k^2) (1 + x log(x/e))) = delta, x: average loss divided by the mean"""
    room = 1 - math.log(1 / delta) * (1 + k * k) / sites
    return 1 / brentq(lambda x: x - x * math.log(x) - room, 1e-300, 1) if room > 0 else math.inf


def plan(factor, k, r, most=6000):
    """smallest number of sites with factor (1 + k/sqrt(G)) <= r"""
    for g in range(1, most):
        f = factor(g, k)
        if math.isfinite(f) and f * (1 + k / math.sqrt(g)) <= r:
            return g


def fleets(folder):
    """name, kind, spread as recorded, and a function that draws the losses of sites"""
    for _ in range(1):
        index, z = json.loads((folder / 'fleets.json').read_text()), np.load(folder / 'fleets.npz')
        for r in index['components']:
            if r['fit'] == 'EB/PL/KS' and r['own']:
                a, b = r['a'], r['b']
                if r['law'] == 'Beta':
                    yield 'mode:' + r['code'], 'components', a / (a + b), math.sqrt(b / (a * (a + b + 1))), lambda rng, size, a=a, b=b: rng.beta(a, b, size)
                else:
                    yield 'mode:' + r['code'], 'components', a / b, 1 / math.sqrt(a), lambda rng, size, a=a, b=b: np.minimum(rng.gamma(a, 1 / b, size), 1)
        for m in index['fleets']:
            x = z[m['name'] + ':f'] / z[m['name'] + ':n']
            yield m['name'], m['kind'], float(x.mean()), float(x.std() / x.mean()), lambda rng, size, x=x: x[rng.integers(0, len(x), size)]


def library(all_fleets, without, share=.9):
    """the quantile of the spreads of the other kinds, every kind with the same weight"""
    kinds = {}
    for _, kind, _, spread, _ in all_fleets:
        if kind != without:
            kinds.setdefault(kind, []).append(spread)
    s = sorted((v, 1 / len(q) / len(kinds)) for q in kinds.values() for v in q)
    return s[int(np.searchsorted(np.cumsum([w for _, w in s]), share - 1e-12))][0]


def main():
    what, out = sys.argv[1], Path(sys.argv[2])
    out.parent.mkdir(parents=True, exist_ok=True)
    if what == 'known':
        grid = (.25, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3)
        clean = lambda v: v if v is not None and math.isfinite(v) else None                 # noqa: E731
        d = dict(factor=[dict(k=k, sites=g, site=clean(S.factor(g, k)), known=clean(known(g, k))) for k in grid for g in range(3, 201)],
                 plans=[dict(k=round(k, 2), level=r, site=plan(S.factor, round(k, 2), r), known=plan(known, round(k, 2), r)) for k in np.arange(.2, 3.01, .1) for r in LEVELS])
        q = [x['known'] / x['site'] for x in d['factor'] if x['known'] and x['site']]
        assert min(q) >= 1 - 1e-9 or all(x['k'] < .3 for x in d['factor'] if x['known'] and x['site'] and x['known'] < x['site'])
        out.write_text(json.dumps(d))
        return print('known / site limit: smallest, median', min(q), float(np.median(q)), 'plans at spread 1', [x for x in d['plans'] if x['k'] == 1])
    everything, part, parts, rows = list(fleets(Path(sys.argv[3]))), int(sys.argv[4]), int(sys.argv[5]), []
    for name, kind, mu, spread, draw in everything[part::parts]:
        rng = np.random.default_rng(zlib.crc32((what + name).encode()))
        row = dict(name=name, kind=kind, mean=mu, spread=spread, designs=[])
        if what == 'borrow':
            cap = library(everything, kind)
            row.update(cap=cap, holds=spread <= cap, planned=plan(S.factor, round(cap, 4), 2), planned_own=plan(S.factor, round(1.5 * spread, 4), 2))
        for g in SITES:
            p = draw(rng, (DRAWS, g))
            x = p.mean(1)
            if what == 'borrow':
                row['designs'].append(dict(sites=g, wrong=float((np.minimum(x * S.factor(g, cap), 1) < mu * (1 - 1e-9)).mean())))
                continue
            s = p.std(1, ddof=1) / np.maximum(x, 1e-300)
            own = R.factor_of(s, g)
            for c in (.5, .75, 1):
                u = np.minimum(x * S.factor(g, c * spread), 1)
                v = np.where(s > c * spread, np.maximum(np.minimum(x * own, 1), u), u)
                row['designs'].append(dict(sites=g, cap=c, wrong=float((u < mu * (1 - 1e-9)).mean()), wrong_raised=float((v < mu * (1 - 1e-9)).mean()),
                                           raised=float((s > c * spread).mean()), dearer=float(np.median(v) / np.median(u))))
        rows.append(row)
    out.write_text(json.dumps(rows))
    print(what, part, len(rows), 'fleets')


if __name__ == '__main__':
    main()
