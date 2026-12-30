"""The fleets of self-driving cars, railways and mines; they are added to the fleets in OUT.   python study/more_fleets.py SOURCES OUT

A fleet is a population of sites, every site with its number of trials and of failed ones.

    name        place            failures                                                                                                    files in SOURCES
    cars        California       takeovers of the self-driving test cars of a maker in a year, per mile (1,000 miles or more; 20 takeovers)  self-driving-cars/milesYEAR.csv
    railways    United States    reported train accidents of a railway in a year, per train mile (100,000 train miles or more)               railway-accidents/miles.json, accidents.json
    mines       United States    injuries with lost or restricted days at a mine in a year, per hour worked (50,000 hours or more)           mine-injuries/MinesProdYearly.zip, Accidents.zip

A year of the cars runs from December of the year before to November. Kept are fleets with 30 sites or more. The injuries of contractors are left out, because their hours are recorded elsewhere.
"""
import csv
import io
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
META, DATA = [], {}
LEAST = dict(cars=1000, railways=100000, mines=50000)
CLASSES = {('C', '01'): 'coal-underground', ('C', '03'): 'coal-surface', ('M', '01'): 'metal-underground', ('M', '03'): 'pits', ('M', '30'): 'mills'}


def add(kind, series, year, sites, fewest=0):
    sites = [(s, f, n) for s, f, n in sorted(sites) if n >= LEAST[kind]]
    f, n = np.array([s[1] for s in sites], float), np.array([s[2] for s in sites], float)
    if len(sites) < 30 or f.sum() < max(fewest, 1) or (f / n).mean() > .5:
        return print('left out', series, year, len(sites), 'sites', int(f.sum()), 'failures')
    n, x = np.round(n), f / np.round(n)
    mu, var, noise = x.mean(), x.var(), (x * (1 - x) / (n - 1)).mean()
    name = f'{series}-{year}'
    META.append(dict(name=name, kind=kind, sites=len(f), trials=float(n.sum()), failures=float(f.sum()), mean=float(mu), spread=float(np.sqrt(max(var - noise, 0)) / mu),
                     spread_seen=float(np.sqrt(var) / mu), spotless=float((f == 0).mean()), worst=float(x.max()), period=year, series=series, least=LEAST[kind], site=[s[0] for s in sites]))
    DATA[name + ':f'], DATA[name + ':n'] = f, n


def number(s):
    s = re.sub(r'[^0-9.]', '', s or '')
    return float(s) if s not in ('', '.') else 0.


def cars():
    for y in range(2020, 2025):
        d = defaultdict(lambda: defaultdict(lambda: [0., 0.]))
        with open(SRC / f'self-driving-cars/miles{y}.csv', encoding='utf-8-sig', errors='replace') as h:
            rows = csv.reader(h)
            next(rows)
            for r in rows:
                if len(r) > 15 and r[0].strip() and r[2].strip():
                    q = d[re.match(r'[a-z]+', r[0].strip().lower()).group(0)][r[2].strip()]
                    q[0], q[1] = q[0] + number(r[3]), q[1] + sum(number(v) for v in r[4:16])
        for maker, v in sorted(d.items()):
            if len(v) >= 30:
                add('cars', f'cars-{maker}', y, [(f'car {i + 1}', *v[k]) for i, k in enumerate(sorted(v))], fewest=20)


def railways():
    miles, hits = defaultdict(float), defaultdict(float)
    for r in json.loads((SRC / 'railway-accidents/miles.json').read_text()):
        if r.get('railroadcode') and r.get('year', '').isdigit():
            miles[int(r['year']), r['railroadcode']] += float(r.get('miles') or 0)
    for r in json.loads((SRC / 'railway-accidents/accidents.json').read_text()):
        if r.get('reportingrailroadcode') and r.get('year', '').isdigit():
            hits[int(r['year']), r['reportingrailroadcode']] += float(r['n'])
    for y in range(1975, 2026):
        add('railways', 'railways', y, [(k, hits.get((y, k), 0.), n) for (t, k), n in miles.items() if t == y])


def mines():
    def rows(name):
        z = zipfile.ZipFile(SRC / 'mine-injuries' / name)
        return csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]), 'latin1'), delimiter='|')
    hours, hurt = defaultdict(float), defaultdict(float)
    for r in rows('MinesProdYearly.zip'):
        c = CLASSES.get((r['C_M_IND'], r['SUBUNIT_CD']))
        if c and r['CALENDAR_YR'].isdigit():
            hours[c, int(r['CALENDAR_YR']), r['MINE_ID']] += number(r['ANNUAL_HRS'])
    for r in rows('Accidents.zip'):
        c = CLASSES.get((r['COAL_METAL_IND'], r['SUBUNIT_CD']))
        if c and (r['CAL_YR'] or '').isdigit() and not (r['CONTRACTOR_ID'] or '').strip() and r['DEGREE_INJURY_CD'] in ('01', '02', '03', '04', '05'):    # contractors' hours are kept apart
            hurt[c, int(r['CAL_YR']), r['MINE_ID']] += 1
    for c in CLASSES.values():
        for y in range(2000, 2026):
            add('mines', f'mines-{c}', y, [(m, hurt.get((c, y, m), 0.), h) for (k, t, m), h in hours.items() if k == c and t == y])


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for part in (cars, railways, mines):
        part()
    old = json.loads((OUT / 'fleets.json').read_text()) if (OUT / 'fleets.json').exists() else dict(fleets=[], components=[])
    data = dict(np.load(OUT / 'fleets.npz')) if (OUT / 'fleets.npz').exists() else {}
    names = {m['name'] for m in META}
    old['fleets'] = [m for m in old['fleets'] if m['name'] not in names] + META
    np.savez_compressed(OUT / 'fleets.npz', **{**data, **DATA})
    (OUT / 'fleets.json').write_text(json.dumps(old, indent=0))
    print(len(META), 'fleets added,', len(old['fleets']), 'in all')
