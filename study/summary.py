"""The results of all designs, summed up.   python study/summary.py FLEETS RESULTS OUT.json

RESULTS holds the folder demonstrations/ (one file per fleet), the folder worst/ and next_period.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import groupbound as S  # noqa: E402

FLEETS, RES, OUT = map(Path, sys.argv[1:4])
KINDS = ('components', 'lifts', 'power', 'railways', 'mines', 'cards', 'rockets', 'airports', 'aircraft', 'cars', 'rides')
COUNTS = ('site', 'pooled', 't', 'design', 'bootstrap', 'bca', 'ratio', 'bayes')
LOSSES = ('site', 't', 'bootstrap', 'bca', 'estimated', 'hoeffding', 'bernstein', 'betting')
CAPS = (.5, .75, 1, 1.5, 2)


def planned(k, r):
    """smallest number of sites that shows a level of r times the mean in at least half of all demonstrations, whatever the fleet of spread k"""
    for g in range(1, 5000):
        if S.shrink(g, round(k, 6)) > 0 and S.factor(g, round(k, 6)) * (1 + k / math.sqrt(g)) <= r:
            return g


def main():
    d = json.loads((FLEETS / 'fleets.json').read_text())
    kind = {m['name']: m for m in d['fleets']}
    runs = []
    for f in sorted((RES / 'demonstrations').glob('*.json')):
        r = json.loads(f.read_text())
        m = kind.get(r['name'])
        r['kind'] = m['kind'] if m else 'components'
        runs.append(r)
    out = dict(runs=len(runs), fleets={}, methods={}, price={}, plans={}, by_sites={})
    print(len(runs), 'fleets read')
    for k in KINDS:
        v = [r for r in runs if r['kind'] == k]
        if v:
            s, mu = np.array([r['spread'] for r in v]), np.array([r['mean'] for r in v])
            many = [kind[r['name']]['sites'] for r in v if r['name'] in kind]
            out['fleets'][k] = dict(fleets=len(v), sites=[min(many), max(many)] if many else None, mean=[float(mu.min()), float(mu.max())], spread=[float(s.min()), float(np.median(s)), float(s.max())],
                                    trials=float(sum(kind[r['name']]['trials'] for r in v if r['name'] in kind)))
    # designs with 5 to 20 sites
    few = lambda q: 5 <= q['sites'] <= 20                                                          # noqa: E731
    for k in KINDS + ('all',):
        w = [q for r in runs if k in (r['kind'], 'all') for q in r['designs']]
        if not w:
            continue
        row = {}
        for name, group, form in [(m, COUNTS, 'counts') for m in COUNTS] + [(m, LOSSES, 'losses') for m in LOSSES]:
            q = [x['methods'][name]['wrong'] for x in w if few(x) and name in x['methods'] and (x['trials'] is None) == (form == 'losses')]
            if q:
                row[f'{form} {name}'] = dict(designs=len(q), over5=float(np.mean(np.array(q) > .05)), over10=float(np.mean(np.array(q) > .10)), median=float(np.median(q)), largest=float(max(q)))
        every = [x['methods']['site']['wrong'] for x in w]
        row['site, all designs'] = dict(designs=len(every), largest=float(max(every)))
        for c in CAPS:
            q = [x['methods'][f'cap {c}']['wrong'] for x in w if f'cap {c}' in x['methods']]
            row[f'cap {c}'] = dict(designs=len(q), over5=float(np.mean(np.array(q) > .05)), largest=float(max(q)))
        out['methods'][k] = row
    # by number of sites and expected failures: quantiles over the fleets
    for g in (3, 5, 8, 12, 20, 30, 50, 100):
        for e in (.1, .3, 1, 3, 10, 'measured'):
            for name in dict.fromkeys(COUNTS + LOSSES):
                q = [(x['methods'][name]['wrong'], x['methods'][name]['median'], x['methods'][name]['none']) for r in runs for x in r['designs'] if x['sites'] == g and x['expected'] == e and name in x['methods']]
                if q:
                    q = np.array(q)
                    out['by_sites'][f'{name}|{g}|{e}'] = dict(wrong=np.quantile(q[:, 0], [0, .1, .5, .9, 1]).tolist(), limit=np.quantile(q[:, 1], [.1, .5, .9]).tolist(), none=float(np.median(q[:, 2])))
    # cost against the likelihood of the beta-binomial model
    for g in (5, 8, 12, 20, 30, 50, 100):
        q = [x['methods']['site']['median'] / x['methods']['ratio']['median'] for r in runs for x in r['designs'] if x['sites'] == g and x['expected'] in (1, 3, 10)]
        if q:
            out['price'][g] = np.quantile(q, [.1, .5, .9]).tolist()
    # plans
    need = []
    for r in runs:
        w = {x['sites']: x['methods']['cap 1']['shown'] for x in r['designs'] if x['trials'] is None}
        for i, level in enumerate(r['levels']):
            p = planned(r['spread'], level)
            enough = next((g for g in sorted(w) if w[g][i] >= .5), None)
            tested = next((g for g in sorted(w) if p and g >= p), None)
            need.append(dict(name=r['name'], kind=r['kind'], spread=r['spread'], level=level, planned=p, enough=enough, tested=tested, shown=w[tested][i] if tested else None))
    out['plans'] = need
    out['caps'] = json.loads((RES / 'next_period.json').read_text()) if (RES / 'next_period.json').exists() else []
    out['worst'] = [json.loads(f.read_text()) for f in sorted((RES / 'worst').glob('*.json'))]
    OUT.write_text(json.dumps(out))

    a = out['methods']['all']
    print('site limit: largest share wrong', a['site, all designs'])
    for k, row in out['methods'].items():
        print('  %-11s' % k, ' '.join('%s %.0f/%.0f/%.0f' % (m.replace('counts ', '').replace('losses ', 'L:'), 100 * v['over5'], 100 * v['over10'], 100 * v['largest']) for m, v in row.items() if 'over10' in v))
    print('  caps', {c: (round(a[f'cap {c}']['over5'], 3), round(a[f'cap {c}']['largest'], 3)) for c in CAPS})
    print('cost against the likelihood limit', {g: [round(x, 2) for x in v] for g, v in out['price'].items()})
    q = [x for x in need if x['shown'] is not None]
    print('plans', len(q), 'at the planned number at least half show the level in', sum(x['shown'] >= .5 for x in q), 'smallest share', min(x['shown'] for x in q))
    both = [(x['planned'], x['enough']) for x in need if x['planned'] and x['enough']]
    print('   planned / enough, median by level', {l: round(float(np.median([x['planned'] / x['enough'] for x in need if x['level'] == l and x['planned'] and x['enough'] and x['enough'] > 3])), 2) for l in (1.5, 2, 3, 5)}, len(both))
    if out['caps']:
        for k in ('lifts', 'power', 'railways', 'mines', 'cards', 'rockets', 'cars', 'rides', None):
            v = [c for c in out['caps'] if k in (c['kind'], None)]
            print('caps from the earlier period:', k or 'all', len(v), {s: ('holds %.0f%%' % (100 * np.mean([c['ratio'] <= s for c in v])), 'largest wrong %.3f' % max(max(w for n, w in c['wrong'].items() if n.startswith(f'{s}|')) for c in v)) for s in (1, 1.25, 1.5, 2)})
    if out['worst']:
        print(len(out['worst']), 'searches, largest', max(q['largest'] for w in out['worst'] for q in w['rows']))


if __name__ == '__main__':
    main()
