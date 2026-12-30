"""Limits from the gamma model, the normal model and the design effect that are given the same cap as the site limit.   python study/same_cap.py FLEETS OUT.json PART PARTS

The fleets are divided into PARTS parts; PART (0, 1, ...) says which one is computed.
"""
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import betaincinv

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import demonstrations as R  # noqa: E402

Z = stats.norm.ppf(.95)


def gamma_limit(c, m, sites, k):
    q = betaincinv(sites / k**2, np.asarray(c, float) + 1, .05)
    return np.minimum((1 - q) / (q * m * k**2), 1)


def gamma_factor(sites, k):
    return sites / k**2 / stats.gamma.ppf(.05, sites / k**2)


def normal_limit(x, m, sites, k):
    """a with a - z sqrt(k^2 a^2/G + a(1 - a)/(G m)) = x: the larger root of a quadratic equation"""
    r = 0 if m is None else 1 / m
    s = Z * Z / sites
    a, b, c = 1 - s * (k * k - r), -(2 * x + s * r), x * x
    if a <= 0:
        return np.ones_like(x)
    return np.minimum((-b + np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a), 1)


def design_limit(c, m, sites, k):
    n = sites * m
    x = np.minimum(np.asarray(c, float) / n, 1 - 1e-12)
    size = n / (1 + (m - 1) * np.minimum(k * k * x / (1 - x), 1))
    return stats.beta.ppf(.95, x * size + 1, np.maximum(size - x * size, 1e-9))


def names(index):
    return ['mode:' + r['code'] for r in index['components'] if r['fit'] == 'EB/PL/KS' and r['own']] + [m['name'] for m in index['fleets']]


def main():
    folder, out, part, parts, rows = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), []
    index, z = json.loads((folder / 'fleets.json').read_text()), np.load(folder / 'fleets.npz')
    for name in names(index)[part::parts]:
        rng = np.random.default_rng(zlib.crc32(('same cap' + name).encode()))
        if name.startswith('mode:'):
            row = next(r for r in index['components'] if r['code'] == name[5:] and r['fit'] == 'EB/PL/KS')
            a, b = row['a'], row['b']
            mu, spread = (a / (a + b), math.sqrt(b / (a * (a + b + 1)))) if row['law'] == 'Beta' else (a / b, 1 / math.sqrt(a))
            share, draw = None, (lambda size: rng.beta(a, b, size)) if row['law'] == 'Beta' else (lambda size: np.minimum(rng.gamma(a, 1 / b, size), 1))
        else:
            share = z[name + ':f'] / z[name + ':n']
            mu, spread = float(share.mean()), float(share.std() / share.mean())
        cap = math.ceil(10 * spread - 1e-9) / 10
        for sites in R.SITES:
            p, done = share[rng.integers(0, len(share), (R.DRAWS, sites))] if share is not None else draw((R.DRAWS, sites)), set()
            for expected in R.EXPECTED + ('measured',):
                m = None if expected == 'measured' else max(1, round(expected / mu))
                if m in done:
                    continue
                done.add(m)
                if m is None:
                    x = p.mean(1)
                    got = dict(gamma=np.minimum(x * gamma_factor(sites, cap), 1), normal=normal_limit(x, None, sites, cap))
                    got.update({f'gamma {s}': np.minimum(x * gamma_factor(sites, s * spread), 1) for s in (.5, .75, 1, 1.5, 2)})
                else:
                    c = rng.binomial(m, p).sum(1)
                    got = dict(gamma=gamma_limit(c, m, sites, cap), normal=normal_limit(c / (sites * m), m, sites, cap), design=design_limit(c, m, sites, cap))
                    got.update({f'gamma {s}': gamma_limit(c, m, sites, s * spread) for s in (.5, .75, 1, 1.5, 2)})
                rows.append(dict(name=name, spread=spread, cap=cap, sites=sites, trials=m, expected=expected, methods={k: dict(wrong=float((u < mu * (1 - 1e-9)).mean()), median=float(np.median(u) / mu)) for k, u in got.items()}))
    out.write_text(json.dumps(rows))
    print(part, len(rows), 'designs; largest share wrong', {k: max(r['methods'][k]['wrong'] for r in rows if k in r['methods']) for k in ('gamma', 'normal', 'design')})


if __name__ == '__main__':
    main()
