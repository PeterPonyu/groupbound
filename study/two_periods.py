"""From the record of one period to a claim on the next.   python study/two_periods.py FLEETS OUT.json

For every pair of periods: the claimed level is twice the mean of the earlier period, the cap is 1.5 times its spread, and the number of sites follows from the cap. So many sites are
drawn from the later period without replacement. A claim is issued if the limit is at most the level; a limit is wrong if it lies below the mean of the later period. Cars, railways and
mines are tested with their counts by counts.py.
"""
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import stats

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import next_period as later  # noqa: E402
import groupbound as S  # noqa: E402

DRAWS, RATIO, SAFETY = 20000, 2., 1.5


def both(folder):
    """the pairs of next_period.py with the losses and trials of both periods"""
    index, z = json.loads((folder / 'fleets.json').read_text())['fleets'], np.load(folder / 'fleets.npz')
    by = {(m['series'], m.get('period')): m['name'] for m in index}
    q = np.load(folder / 'rides_counts.npz')
    for meta, share in later.pairs(folder):
        if meta['kind'] in ('cars', 'railways', 'mines'):
            continue
        if meta['kind'] == 'rides':
            w, d = meta['series'].split('-', 1)
            g, k = ('people', 'vehicles', 'signals').index(w), list(q['detectors']).index(d)
            many = q['labelled'][g] >= 5
            part = [(q['missed'][k, 2, g][many & (q['night'] == v)].astype(float), q['labelled'][g][many & (q['night'] == v)].astype(float)) for v in (0, 1)]
        else:
            part = [(z[by[meta['series'], y] + ':f'], z[by[meta['series'], y] + ':n']) for y in (meta['earlier'], meta['later'])]
        assert np.allclose(part[1][0] / part[1][1], share)
        yield meta, part


def plan(cap, r=RATIO):
    for g in range(1, 20000):
        if S.shrink(g, cap) > 0 and S.factor(g, cap) * (1 + cap / math.sqrt(g)) <= r:
            return g


if __name__ == '__main__':
    rows, known = [], {}
    for meta, ((f0, n0), (f, n)) in both(Path(sys.argv[1])):
        first, share = f0 / n0, f / n
        level, cap, mu = RATIO * first.mean(), round(SAFETY * float(first.std() / first.mean()), 4), float(share.mean())
        g = known.setdefault(cap, plan(cap))
        row = dict(meta, mean_before=float(first.mean()), mean=mu, level=float(level), cap=cap, sites=g, fleet=len(share), whole=g > len(share))
        if not row['whole']:
            rng = np.random.default_rng(zlib.crc32(('whole' + meta['series'] + str(meta['later'])).encode()))
            pick = np.argsort(rng.random((DRAWS, len(share))), 1)[:, :g] if len(share) <= 500 else np.array([rng.choice(len(share), g, replace=False) for _ in range(DRAWS)])
            x, a, b = share[pick], f[pick].sum(1), n[pick].sum(1)
            got = dict(site=x.mean(1) * S.factor(g, cap), t=x.mean(1) + stats.t.ppf(.95, g - 1) * x.std(1, ddof=1) / math.sqrt(g), pooled=stats.beta.ppf(.95, a + 1, np.maximum(b - a, 1e-9)))
            row['issued'] = {k: float((v <= level).mean()) for k, v in got.items()}
            row['below'] = {k: float((v < mu * (1 - 1e-12)).mean()) for k, v in got.items()}
        rows.append(row)
    Path(sys.argv[2]).write_text(json.dumps(rows))
    v = [r for r in rows if not r['whole']]
    print(len(rows), 'pairs,', len(rows) - len(v), 'need the whole fleet; sites planned', min(r['sites'] for r in v), 'to', max(r['sites'] for r in v))
    for k in ('lifts', 'power', 'cards', 'rockets', 'rides'):
        w = [r for r in v if r['kind'] == k]
        if w:
            print(k, len(w), 'largest share of wrong limits', {m: round(max(r['below'][m] for r in w), 4) for m in w[0]['below']}, 'smallest share of issued claims where the later mean is not higher', [round(min(r['issued'][m] for r in w if r['mean'] <= r['mean_before']), 3) if any(r['mean'] <= r['mean_before'] for r in w) else None for m in ('site', 't', 'pooled')],
                  'later mean above the level', [(r['series'], r['later'], round(r['mean'] / r['level'], 2), {m: round(q, 3) for m, q in r['issued'].items()}) for r in w if r['mean'] > r['level']][:3])
