"""Operating records of unequal length: three ways to the site limit.   python study/records.py FLEETS OUT.json PART PARTS

For the fleets whose trials are counted. A site enters with its own number of recorded trials times a factor that is the same for the whole fleet, so that an average site has 1, 3 or 10
failures. 12, 20 or 50 sites are drawn 20,000 times. The three ways:

    rates    average of the sites' failure rates times the factor for measured losses; the cap covers the spread of recorded rates
    common   the first trials of every record, up to the length of the shortest record in the fleet
    counts   all failures and all trials, with the limit for unequal numbers of trials

Beside them the binomial limit of all trials pooled and the t limit of the rates. The fleets are divided into PARTS parts; PART (0, 1, ...) says which one is computed.
"""
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import stats

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import demonstrations as R  # noqa: E402
import groupbound as S  # noqa: E402

SITES, EXPECTED, DRAWS, FEW = (12, 20, 50), (1, 3, 10), 20000, 4000
KINDS = ('cards', 'rockets', 'airports', 'aircraft', 'cars', 'railways', 'mines')


def fleets(folder):
    index, z = json.loads((folder / 'fleets.json').read_text()), np.load(folder / 'fleets.npz')
    for m in index['fleets']:
        if m['kind'] in KINDS:
            yield m['name'], m['kind'], z[m['name'] + ':f'], z[m['name'] + ':n']


def too_low(pick, trials, c, mu, k, delta=S.DELTA):
    """does the site limit for c failures lie below mu? pick: draws x sites, trials of every site of the fleet, c: failures per draw. The law of the failures in the worst fleet of mean mu comes from its
    characteristic function, one factor per site"""
    q = S._q(mu, k)
    p = min(mu / q, 1.0)
    most, wrong, table = trials[pick].sum(1) * mu, np.empty(len(pick), bool), {}
    order = np.argsort(most)
    for i in range(0, len(pick), 100):                                          # draws of similar size together: a short grid is enough for most of them
        now = order[i:i + 100]
        size = 2 ** math.ceil(math.log2(max(6 * most[now].max() + 12 * math.sqrt(most[now].max() * (1 + k * k)) + 4 * c[now].max() + 64, 256)))
        if size not in table:
            wave = np.exp(2j * np.pi * np.arange(size // 2 + 1) / size)
            table = {size: np.log(1 - q + q * np.exp(trials[:, None] * np.log(1 - p + p * wave)))}
        law = np.fft.irfft(np.conj(np.exp(table[size][pick[now]].sum(1))), size, axis=1)
        up = np.cumsum(np.cumsum(np.cumsum(law, 1), 1), 1)                       # up[t - 1] = E[(t - F + 1)(t - F)/2]
        for a, b in zip(up, now):
            t = np.arange(c[b] + 1, min(4 * c[b] + 200, size // 2))
            wrong[b] = (a[t - 1] / ((t - c[b] + 1.) * (t - c[b]) / 2)).min() <= delta
    return wrong


def tenth(k):
    return math.ceil(10 * k - 1e-9) / 10


def main():
    folder, out, rows, part, parts = Path(sys.argv[1]), Path(sys.argv[2]), [], *(map(int, sys.argv[3:5]) if len(sys.argv) > 3 else (0, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    for name, kind, f, n in list(fleets(folder))[part::parts]:
        p, rng = f / n, np.random.default_rng(zlib.crc32(('records' + name).encode()))
        mu, own = float(p.mean()), tenth(p.std() / p.mean())
        for e in EXPECTED:
            scale = e / (n * p).mean()
            m = np.maximum(np.round(n * scale), 1).astype(np.int64)
            m0, shares = int(m.min()), tenth(math.sqrt(p.var() + (p * (1 - p) / m).mean()) / mu)
            for g in SITES:
                pick = rng.integers(0, len(p), (DRAWS, g))
                hits = rng.binomial(m[pick], p[pick])
                x, c, few = hits / m[pick], hits.sum(1), rng.binomial(m0, p[pick]).sum(1)
                got = dict(rates=np.minimum(x.mean(1) * S.factor(g, shares), 1), common=R.table(int(few.max()), m0, g, own)[few], pooled=stats.beta.ppf(.95, c + 1, m[pick].sum(1) - c),
                           t=x.mean(1) + stats.t.ppf(.95, g - 1) * x.std(1, ddof=1) / math.sqrt(g))
                rows.append(dict(name=name, kind=kind, mean=mu, ratio=mu / float(f.sum() / n.sum()), sites=g, expected=e, shortest=m0, longest=int(m.max()), cap=own, cap_shares=shares,
                                 wrong=dict({w: float((v < mu * (1 - 1e-9)).mean()) for w, v in got.items()}, counts=float(too_low(pick[:FEW], m, c[:FEW], mu, own).mean())),
                                 median={w: float(np.median(v) / mu) for w, v in got.items()}))
        out.write_text(json.dumps(rows))
    print(part, len(rows), 'designs; largest share wrong', {w: max(r['wrong'][w] for r in rows) for w in ('rates', 'common', 'counts', 'pooled', 't')})


if __name__ == '__main__':
    main()
