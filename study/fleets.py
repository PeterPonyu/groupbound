"""The fleets of eight public sources; more_fleets.py adds cars, railways and mines.   python study/fleets.py SOURCES OUT

A fleet is a population of sites. Every site has a number of trials and a number of failed ones (hours and hours out of service for lifts and power networks). Kept are the sites
with at least the number of trials given below, and the fleets with at least 30 such sites and a mean between 0 and 1/2.

    name            place                 failures                                                                            file in SOURCES
    components      105 nuclear plants    failure modes with a published distribution between plants (INL/EXT-21-65055)       nuclear-components/AvgPara2020.txt (pdftotext -layout)
    cards           supercomputer Titan   graphics cards per cabinet that fail within a year (50 or more cards)               titan-gpu/gc_full.csv
    lifts           subway of New York    hours out of service of a lift or an escalator in a year (6 months or more)         subway-lifts/parts/*.csv
    power           Brazil                hours without supply per customer in a network area in a year (12 months)           power-continuity/*.parquet
    airports        United States         cancelled departures in January 2024 (100 or more scheduled)                        flights/2024-01.zip
    aircraft        United States         arrivals 15 minutes or more late in January 2024 (50 or more flights)               flights/2024-01.zip
    rockets         worldwide             failed orbital launches per type of launcher in a period (5 or more launches)       rocket-launches/launch.tsv
    rides           road drives           labelled people, vehicles, signals that a detector misses on a drive (5 or more)    road-drives/rides_counts.npz, made by drives.py

Writes fleets.npz (failures and trials of every site), fleets.json (one entry per fleet) and places.json (the place of every site). The finished files are part of the source data.
"""
import csv
import glob
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
META, DATA = [], {}


def add(name, kind, f, n, **more):
    f, n = np.asarray(f, float), np.asarray(n, float)
    if len(f) < 30 or not 0 < (f / n).mean() <= .5:
        return print('left out', name, len(f), round(float((f / n).mean()), 5) if len(f) else '')
    x = f / n
    mu, var = x.mean(), x.var()
    noise = (x * (1 - x) / np.maximum(n - 1, 1)).mean() if kind in ('cards', 'airports', 'aircraft', 'rockets', 'rides') else 0.          # trials that pass or fail
    META.append(dict(name=name, kind=kind, sites=len(f), trials=float(n.sum()), failures=float(f.sum()), mean=float(mu), spread=float(np.sqrt(max(var - noise, 0)) / mu),
                     spread_seen=float(np.sqrt(var) / mu), spotless=float((f == 0).mean()), worst=float(x.max()), **more))
    DATA[name + ':f'], DATA[name + ':n'] = f, n


def components():
    """Table 1 of the report: failures on record and the distribution of the failure probability between plants"""
    text = (SRC / 'nuclear-components/AvgPara2020.txt').read_text().split('\n')
    start = [i for i, l in enumerate(text) if l.strip().startswith('Table 1. Component UR data and results.') and '....' not in l][0]
    stop = [i for i, l in enumerate(text) if i > start and l.strip().startswith('Table 2. Train UA')][0]
    rows, group = [], None
    for i in range(start, stop):
        m = re.search(r'(Beta|Gamma)\s+(EB/PL/KS|JNID/IL)\s+(.*)', text[i])
        if not m:
            continue
        before, v = text[i][:m.start()], m.group(3).split()
        code = re.search(r'\b([A-Z]{2,6}[A-Z0-9]*(?:-[A-Z0-9<>≤/]+)+)', before)
        if not code:                                                            # the code stands on the lines above and below
            parts = [re.search(r'^\s*(?:[A-Z][a-z][^-]*)?\s*((?:[A-Z]{2,6}-)?[A-Z0-9<>-]*[A-Z0-9<>]-?)(?=\s{2,}|\s*$)', text[j]) for j in (i - 1, i + 1)]
            code = re.match('(.*)', ''.join(q.group(1) for q in parts if q) or '?')
        source = re.search(r'EPIX/RADS\s+([\d,]+|--)?', before)
        rows.append(dict(line=i, code=code.group(1) if code else None, law=m.group(1), fit=m.group(2), mean=float(v[2]), a=float(v[4]), b=float(v[5]), own='EPIX' in before,
                         failures=int(source.group(1).replace(',', '')) if source and source.group(1) and source.group(1) != '--' else None))
    return rows


def cards():
    first = {}
    held = defaultdict(list)
    where = re.compile(r'c(\d+)-(\d+)c')
    for r in csv.DictReader(open(SRC / 'titan-gpu/gc_full.csv')):
        if r['event'].strip():
            first[r['SN']] = min(first.get(r['SN'], '9'), r['remove'])
        if r['insert'].strip():
            held[r['SN']].append((r['insert'], r['remove'], where.match(r['location']).groups()))
    for y in (2015, 2016, 2017, 2018):
        n, f = defaultdict(int), defaultdict(int)
        for s, parts in held.items():
            here = [c for a, b, c in parts if a < f'{y}-01-01' <= b]
            if here and first.get(s, '9') >= f'{y}-01-01':
                n[here[0]] += 1
                f[here[0]] += first.get(s, '9') < f'{y + 1}-01-01'
        k = sorted((c for c in n if n[c] >= 50), key=lambda c: (int(c[1]), int(c[0])))
        add(f'cards-{y}', 'cards', [f[c] for c in k], [n[c] for c in k], period=y, series='cards', row=[int(c[1]) for c in k], column=[int(c[0]) for c in k])


def lifts():
    d = defaultdict(lambda: [0., 0., 0])
    for p in glob.glob(str(SRC / 'subway-lifts/parts/*.csv')):
        for r in csv.DictReader(open(p)):
            try:
                a, t = float(r['_24_hour_hours_available']), float(r['_24_hour_total_hours'])
            except ValueError:
                continue
            q = d[r['equipment_type'], int(r['month'][:4]), r['equipment_code']]
            q[0], q[1], q[2] = q[0] + min(max(t - a, 0), t), q[1] + t, q[2] + 1
    for kind in ('Elevator', 'Escalator'):
        for y in range(2015, 2027):
            v = [(k[2], q) for k, q in sorted(d.items()) if k[0] == kind and k[1] == y and q[2] >= 6 and q[1] > 0]
            add(f'{kind.lower()}s-{y}', 'lifts', [q[0] for _, q in v], [q[1] for _, q in v], period=y, series=kind.lower() + 's', site=[c for c, _ in v])


def power():
    import pyarrow.parquet as pq
    for p in sorted(glob.glob(str(SRC / 'power-continuity/*.parquet'))):
        t = pq.read_table(p, columns=['IdeConjUndConsumidoras', 'SigIndicador', 'AnoIndice', 'NumPeriodoIndice', 'VlrIndiceEnviado'], filters=[('SigIndicador', '=', 'DEC')]).to_pandas()
        t['v'] = t.VlrIndiceEnviado.astype(str).str.replace(',', '.').astype(float)
        t = t.drop_duplicates(['IdeConjUndConsumidoras', 'AnoIndice', 'NumPeriodoIndice'])
        for y, g in t.groupby('AnoIndice'):
            s = g.groupby('IdeConjUndConsumidoras').v.agg(['sum', 'size'])
            s = s[(s['size'] == 12) & (s['sum'] >= 0) & (s['sum'] <= 8760)]
            add(f'power-{int(y)}', 'power', s['sum'], np.full(len(s), 8760.), period=int(y), series='power')


def flights():
    z = zipfile.ZipFile(SRC / 'flights/2024-01.zip')
    port, craft = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    with z.open(next(n for n in z.namelist() if n.endswith('.csv'))) as h:
        for r in csv.DictReader(io.TextIOWrapper(h, 'latin1')):
            gone = float(r['Cancelled'] or 0) > 0
            port[r['Origin']][0] += gone
            port[r['Origin']][1] += 1
            if r['Tail_Number'] and r['ArrDel15']:
                craft[r['Tail_Number']][0] += float(r['ArrDel15']) > 0
                craft[r['Tail_Number']][1] += 1
    for name, d, least in (('airports-2024', port, 100), ('aircraft-2024', craft, 50)):
        v = [q for k, q in sorted(d.items()) if q[1] >= least]
        add(name, name.split('-')[0], [q[0] for q in v], [q[1] for q in v], period=2024, series=name.split('-')[0])


def rockets():
    lines = open(SRC / 'rocket-launches/launch.tsv', encoding='utf8', errors='replace').read().split('\n')
    head = lines[0].lstrip('#').split('\t')
    rows = [dict(zip(head, (c.strip() for c in l.split('\t')))) for l in lines[2:] if l]
    for a, b in ((1957, 1969), (1970, 1989), (1990, 2009), (2010, 2026)):
        d = defaultdict(lambda: [0, 0])
        for r in rows:
            code = r['LaunchCode']
            if code[:1] == 'O' and code[1:2] in 'SF' and code[1:2] and a <= int(r['Launch_Date'][:4]) <= b:                                       # orbital, success or failure
                d[r['LV_Type']][0] += code[1] == 'F'
                d[r['LV_Type']][1] += 1
        v = [(k, q) for k, q in sorted(d.items()) if q[1] >= 5]
        add(f'rockets-{a}', 'rockets', [q[0] for _, q in v], [q[1] for _, q in v], period=a, series='rockets', site=[k for k, _ in v])


def rides():
    z = np.load(SRC / 'road-drives/rides_counts.npz')
    for g, w in enumerate(('people', 'vehicles', 'signals')):
        keep = z['labelled'][g] >= 5
        for k, d in enumerate(z['detectors']):
            add(f'rides-{w}-{d}', 'rides', z['missed'][k, 2, g][keep], z['labelled'][g][keep], series=w, detector=str(d))


def places():
    """the place of every site: file of cabinets, borough, company, state, airline"""
    import pyarrow.parquet as pq
    index, z, places = META, DATA, {}
    for m in index:
        if m['kind'] == 'cards':
            places[m['name']] = [f'file {c}' for c in m['column']]
    borough = defaultdict(Counter)
    for p in glob.glob(str(SRC / 'subway-lifts/parts/*.csv')):
        for r in csv.DictReader(open(p)):
            borough[r['equipment_code']][r['borough']] += 1
    for m in index:
        if m['kind'] == 'lifts':
            places[m['name']] = [borough[c].most_common(1)[0][0] for c in m['site']]
    for p in sorted(glob.glob(str(SRC / 'power-continuity/*.parquet'))):
        t = pq.read_table(p, columns=['IdeConjUndConsumidoras', 'SigAgente', 'SigIndicador', 'AnoIndice', 'NumPeriodoIndice', 'VlrIndiceEnviado'], filters=[('SigIndicador', '=', 'DEC')]).to_pandas()
        t['v'] = t.VlrIndiceEnviado.astype(str).str.replace(',', '.').astype(float)
        t = t.drop_duplicates(['IdeConjUndConsumidoras', 'AnoIndice', 'NumPeriodoIndice'])
        for y, g in t.groupby('AnoIndice'):
            s = g.groupby('IdeConjUndConsumidoras').v.agg(['sum', 'size'])
            s = s[(s['size'] == 12) & (s['sum'] >= 0) & (s['sum'] <= 8760)]
            name = f'power-{int(y)}'
            if name + ':f' in z:
                assert np.allclose(s['sum'].to_numpy(), z[name + ':f'])
                who = g.groupby('IdeConjUndConsumidoras').SigAgente.first()
                places[name] = [str(who[i]).strip() for i in s.index]
    port, craft, state, line = Counter(), Counter(), {}, defaultdict(Counter)
    with zipfile.ZipFile(SRC / 'flights/2024-01.zip') as a, a.open(next(n for n in a.namelist() if n.endswith('.csv'))) as h:
        for r in csv.DictReader(io.TextIOWrapper(h, 'latin1')):
            port[r['Origin']] += 1
            state[r['Origin']] = r['OriginState']
            if r['Tail_Number'] and r['ArrDel15']:
                craft[r['Tail_Number']] += 1
                line[r['Tail_Number']][r['Reporting_Airline']] += 1
    places['airports-2024'] = [state[k] for k, n in sorted(port.items()) if n >= 100]
    places['aircraft-2024'] = [line[k].most_common(1)[0][0] for k, n in sorted(craft.items()) if n >= 50]
    for m in index:
        if m['name'] in places:
            assert len(places[m['name']]) == m['sites'], m['name']
    (OUT / 'places.json').write_text(json.dumps(places))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    rows = components()
    for part in (cards, lifts, power, flights, rockets, rides):
        part()
    np.savez_compressed(OUT / 'fleets.npz', **DATA)
    (OUT / 'fleets.json').write_text(json.dumps(dict(fleets=META, components=rows), indent=0))
    places()
    print(len(META), 'fleets', len(rows), 'failure modes')
    for kind in dict.fromkeys(m['kind'] for m in META):
        v = [m for m in META if m['kind'] == kind]
        s = np.array([m['spread'] for m in v])
        print(f"{kind:9s} fleets {len(v):3d} sites {min(m['sites'] for m in v)}-{max(m['sites'] for m in v)} mean {min(m['mean'] for m in v):.4f}-{max(m['mean'] for m in v):.4f} spread {s.min():.2f} {np.median(s):.2f} {s.max():.2f} seen {np.median([m['spread_seen'] for m in v]):.2f}")
