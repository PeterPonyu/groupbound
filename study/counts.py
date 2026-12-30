"""Complete demonstrations with counts for cars, railways and mines.   python study/counts.py FLEETS OUT.json

For every pair of years: the claimed level is twice the mean of the earlier year, the cap is 1.5 times its spread without the part that is due to chance, at least 0.5. Every site has M
trials: 1,000 miles, 100,000 train miles or 50,000 hours. The number of sites is the smallest whose limit is at most the level after as many failures as occur in at most half of all
demonstrations. So many sites are drawn from the later year without replacement, and the failures in M trials of a site follow the hypergeometric distribution of its record. With
PART and PARTS behind OUT.json a part of the pairs is computed.
"""
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import demonstrations as R  # noqa: E402
import groupbound as S  # noqa: E402

DRAWS, RATIO, SAFETY, FLOOR = 20000, 2., 1.5, .5


def pairs(folder):
    index, z = json.loads((folder / 'fleets.json').read_text())['fleets'], np.load(folder / 'fleets.npz')
    series = {}
    for m in index:
        if m['kind'] in ('cars', 'railways', 'mines'):
            series.setdefault(m['series'], []).append(m)
    for name, v in sorted(series.items()):
        v.sort(key=lambda m: m['period'])
        for a, b in zip(v, v[1:]):
            if b['period'] - a['period'] == 1:
                yield dict(kind=b['kind'], series=name, earlier=a['period'], later=b['period'], before=a['spread_seen'], own=a['spread'], least=b['least'], mean_before=a['mean'],
                           names=[a['name'], b['name']]), z[b['name'] + ':f'] / z[b['name'] + ':n']


def plan(mu, m, cap, level, most):
    """smallest number of sites whose limit is at most the level after as many failures as occur in at most half of all demonstrations"""
    for g in range(1, most + 1):
        if g > 1 and S.zero(m, g, cap) < level:
            mean = g * m * mu
            if S.limit(int(mean + math.sqrt(mean * (1 + m * mu * cap * cap))), m, g, cap) <= level:
                return g


def whole(folder, out, part, parts):
    z, rows = np.load(folder / 'fleets.npz'), []
    for i, (meta, share) in enumerate(pairs(folder)):
        if i % parts != part:
            continue
        f, n = z[meta['names'][1] + ':f'], z[meta['names'][1] + ':n']
        m, mu, level, cap = meta['least'], float(share.mean()), RATIO * meta['mean_before'], round(max(SAFETY * meta['own'], FLOOR), 4)
        g = plan(meta['mean_before'], m, cap, level, len(f))
        row = dict(meta, number=i, mean=mu, level=level, cap=cap, sites=g, fleet=len(f), whole=g is None)
        if g:
            rng = np.random.default_rng(zlib.crc32(('whole' + meta['series'] + str(meta['later'])).encode()))
            pick = np.argsort(rng.random((DRAWS, len(f))), 1)[:, :g]
            hits = rng.hypergeometric(f.astype(np.int64)[pick], (n - f).astype(np.int64)[pick], m)
            total, x = hits.sum(1), hits / m
            got = dict(site=R.table(int(total.max()), m, g, cap)[total], t=x.mean(1) + stats.t.ppf(.95, g - 1) * x.std(1, ddof=1) / math.sqrt(g),
                       pooled=stats.beta.ppf(.95, total + 1, g * m - total))
            row['failures'] = np.quantile(total, [.05, .5, .95]).tolist()
            row['issued'] = {k: float((v <= level).mean()) for k, v in got.items()}
            row['below'] = {k: float((v < mu * (1 - 1e-12)).mean()) for k, v in got.items()}
            row['range'] = {k: (np.quantile(v, [.05, .5, .95]) / meta['mean_before']).tolist() for k, v in got.items()}
        rows.append(row)
        out.write_text(json.dumps(rows))
    v = [r for r in rows if not r['whole']]
    print(len(rows), 'pairs,', len(rows) - len(v), 'whole fleet;', 'largest share wrong', {k: max(r['below'][k] for r in v) for k in ('site', 't', 'pooled')} if v else '')


if __name__ == '__main__':
    whole(Path(sys.argv[1]), Path(sys.argv[2]), *(map(int, sys.argv[3:5]) if len(sys.argv) > 3 else (0, 1)))
