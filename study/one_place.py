"""Sites that lie in one place against sites from the whole fleet.   python study/one_place.py FLEETS OUT.json

The first site is drawn at random and the others from the same place: a file of cabinets, a borough, a company, a state, an airline.
"""
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import limits as L  # noqa: E402
import groupbound as S  # noqa: E402

DRAWS = 20000
folder, rows = Path(sys.argv[1]), []
index, z, places = {m['name']: m for m in json.loads((folder / 'fleets.json').read_text())['fleets']}, np.load(folder / 'fleets.npz'), json.loads((folder / 'places.json').read_text())
for name, where in places.items():
    share, where = z[name + ':f'] / z[name + ':n'], np.array(where)
    mu, spread, rng = float(share.mean()), float(share.std() / share.mean()), np.random.default_rng(zlib.crc32(('place' + name).encode()))
    cap = math.ceil(10 * spread - 1e-9) / 10
    for sites in (8, 12, 20):
        label, many = np.unique(where, return_counts=True)
        big = label[many >= sites]
        if len(big) < 2:
            continue
        groups = {q: share[where == q] for q in big}
        size = np.array([len(groups[q]) for q in big], float)
        turn = rng.choice(len(big), DRAWS, p=size / size.sum())
        x = np.empty((DRAWS, sites))
        for i, q in enumerate(big):
            row = np.nonzero(turn == i)[0]
            x[row] = groups[q][np.argsort(rng.random((len(row), len(groups[q]))), 1)[:, :sites]]
        free = share[rng.integers(0, len(share), (DRAWS, sites))]
        r = dict(name=name, kind=index[name]['kind'], sites=sites, places=len(big), covered=float(size.sum() / len(share)), between=float(np.sqrt(np.average((np.array([groups[q].mean() for q in big]) - share.mean())**2, weights=size)) / share.mean()))
        for key, v in (('one place', x), ('whole fleet', free)):
            r[key] = dict(site=float((v.mean(1) * S.factor(sites, cap) < mu * (1 - 1e-9)).mean()), t=float((L.t_limit(v) < mu * (1 - 1e-9)).mean()))
        rows.append(r)
Path(sys.argv[2]).write_text(json.dumps(rows))
print(len(rows), 'designs')
