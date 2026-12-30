"""Caps from earlier records: does the spread of one period hold as a cap for the next one, and how often is the limit wrong?   python study/next_period.py FLEETS OUT.json

Pairs: consecutive years of lifts, escalators, power networks, graphics cards, cars, railways and mines, consecutive periods of launchers, and for each detector the drives by day and
by night. With PART and PARTS behind OUT.json (0 8, 1 8, ...) a part of the pairs is computed.
"""
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import demonstrations as R  # noqa: E402
import groupbound as S  # noqa: E402

FACTORS, SITES, EXPECTED, DRAWS = (1, 1.25, 1.5, 2), (5, 8, 12, 20, 30, 50, 100), (1, 10, 'measured'), 20000


def pairs(folder):
    index, z = json.loads((folder / 'fleets.json').read_text())['fleets'], np.load(folder / 'fleets.npz')
    series = {}
    for m in index:
        if m.get('period') and m['kind'] in ('lifts', 'power', 'cards', 'rockets', 'cars', 'railways', 'mines'):
            series.setdefault(m['series'], []).append(m)
    for name, v in series.items():
        v.sort(key=lambda m: m['period'])
        for a, b in zip(v, v[1:]):
            if name in ('rockets',) or b['period'] - a['period'] == 1:
                yield dict(kind=b['kind'], series=name, earlier=a['period'], later=b['period'], before=a['spread_seen']), z[b['name'] + ':f'] / z[b['name'] + ':n']
    q = np.load(folder.parent / 'rides_counts.npz') if (folder.parent / 'rides_counts.npz').exists() else np.load(folder / 'rides_counts.npz')
    for g, w in enumerate(('people', 'vehicles', 'signals')):
        many = q['labelled'][g] >= 5
        for k, d in enumerate(q['detectors']):
            x = q['missed'][k, 2, g] / np.maximum(q['labelled'][g], 1)
            day, night = x[many & (q['night'] == 0)], x[many & (q['night'] == 1)]
            if len(day) >= 30 and len(night) >= 30 and 0 < x[many].mean() <= .5:
                yield dict(kind='rides', series=f'{w}-{d}', earlier='day', later='night', before=float(day.std() / day.mean())), night


if __name__ == '__main__':
    folder, out, rows, part, parts = Path(sys.argv[1]), Path(sys.argv[2]), [], *(map(int, sys.argv[3:5]) if len(sys.argv) > 3 else (0, 1))
    for i, (meta, share) in enumerate(pairs(folder)):
        if i % parts != part:
            continue
        mu, now = float(share.mean()), float(share.std() / share.mean())
        rng, wrong = np.random.default_rng(zlib.crc32((meta['series'] + str(meta['later'])).encode())), {}
        for sites in SITES:
            p = share[rng.integers(0, len(share), (DRAWS, sites))]
            for e in EXPECTED:
                m = None if e == 'measured' else max(1, round(e / mu))
                total = None if m is None else rng.binomial(m, p).sum(1)
                for s in FACTORS:
                    cap = s * meta['before']
                    u = np.minimum(p.mean(1) * S.factor(sites, cap), 1) if m is None else R.table(int(total.max()), m, sites, cap)[total]
                    wrong[f'{s}|{sites}|{e}'] = float((u < mu * (1 - 1e-9)).mean())
        rows.append(dict(meta, mean=mu, spread=now, ratio=now / meta['before'], wrong=wrong))
    out.write_text(json.dumps(rows))
    for s in FACTORS:
        print('cap times', s, 'holds in', sum(r['ratio'] <= s for r in rows), 'of', len(rows), 'largest share wrong', max(max(v for k, v in r['wrong'].items() if k.startswith(f'{s}|')) for r in rows))
