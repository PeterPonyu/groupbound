"""Median of the limit from all counts for records of unequal length, from 400 of the draws of records.py.   python study/record_sizes.py FLEETS OUT.json PART PARTS

The other medians are written by records.py. A median above 30 times the mean is left open.
"""
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import records as Q  # noqa: E402
import groupbound as S  # noqa: E402

DRAWS = 400


def too_low(pick, trials, c, mu, k, delta=S.DELTA):
    """the same answers as records.too_low; the sites of a draw are counted, so that a draw needs one row instead of one row per site"""
    q = S._q(mu, k)
    p, wrong, last, table = min(mu / q, 1.0), np.empty(len(pick), bool), 0, None
    often = np.zeros((len(pick), len(trials)))
    np.add.at(often, (np.arange(len(pick))[:, None], pick), 1)
    most = often @ trials * mu
    order = np.argsort(most)
    for i in range(0, len(pick), 50):
        now = order[i:i + 50]
        size = 2 ** math.ceil(math.log2(max(6 * most[now].max() + 12 * math.sqrt(most[now].max() * (1 + k * k)) + 4 * c[now].max() + 64, 256)))
        if size != last:
            wave = np.exp(2j * np.pi * np.arange(size // 2 + 1) / size)
            table, last = np.log(1 - q + q * np.exp(trials[:, None] * np.log(1 - p + p * wave))), size
        law = np.fft.irfft(np.conj(np.exp(often[now] @ table)), size, axis=1)
        up = np.cumsum(np.cumsum(np.cumsum(law, 1), 1), 1)
        for a, b in zip(up, now):
            t = np.arange(c[b] + 1, min(4 * c[b] + 200, size // 2))
            wrong[b] = (a[t - 1] / ((t - c[b] + 1.) * (t - c[b]) / 2)).min() <= delta
    return wrong


def median(pick, m, c, mu, own):
    """a with half of the limits below a times the mean, to one percent; None if that is above 30 or above the largest possible mean"""
    top, share = min(30, .98 / mu), lambda a: too_low(pick, m, c, mu * a, own).mean()                                                                          # noqa: E731
    low, high = 1.0, 1.4
    while share(min(high, top)) < .5:
        if high >= top:
            return None
        low, high = high, high * 1.4
    high = min(high, top)
    while high / low > 1.01:
        a = math.sqrt(low * high)
        low, high = (low, a) if share(a) >= .5 else (a, high)
    return math.sqrt(low * high)


def main():
    folder, out, rows, part, parts = Path(sys.argv[1]), Path(sys.argv[2]), [], *(map(int, sys.argv[3:5]) if len(sys.argv) > 3 else (0, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    for name, kind, f, n in list(Q.fleets(folder))[part::parts]:
        p, rng = f / n, np.random.default_rng(zlib.crc32(('records' + name).encode()))
        mu, own = float(p.mean()), Q.tenth(p.std() / p.mean())
        for e in Q.EXPECTED:
            m = np.maximum(np.round(n * (e / (n * p).mean())), 1).astype(np.int64)
            m0 = int(m.min())
            for g in Q.SITES:                                                   # the same draws as in records.py
                pick = rng.integers(0, len(p), (Q.DRAWS, g))
                c = rng.binomial(m[pick], p[pick]).sum(1)
                rng.binomial(m0, p[pick])
                rows.append(dict(name=name, sites=g, expected=e, median=median(pick[:DRAWS], m, c[:DRAWS], mu, own)))
        out.write_text(json.dumps(rows))
    print(part, len(rows), 'designs')


if __name__ == '__main__':
    main()
