"""The beta-binomial model with six priors, and knowledge about the spread from other fleets.   python study/priors.py FLEETS OUT.json PART PARTS [SITES]

Priors for the mean: flat in its logarithm (log), Jeffreys for rates (jeffreys), flat (flat). Priors for the relative spread: flat up to 3 (any), or from the recorded spreads of all other
kinds of fleets, every kind with the same weight (others): log-normal with the mean and the standard deviation of the logarithms of these spreads. Beside them the site limit and the limit
of the gamma model, with the 90% quantile of the same spreads as the cap. 0.1 to 10 expected failures at an average site, 8,000 samples per design.

FLEETS has to hold all kinds of fleets. They are divided into PARTS parts; PART (0, 1, ...) says which one is computed. SITES: numbers of sites, for example 3,30,50,100; otherwise 5, 8, 12
and 20.
"""
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import caps as C  # noqa: E402
import limits as L  # noqa: E402
import demonstrations as R  # noqa: E402
import same_cap as M  # noqa: E402

SITES, EXPECTED, DRAWS = (5, 8, 12, 20), (.1, .3, 1, 3, 10), 8000
WIDTH = np.r_[np.linspace(.03, .27, 5, endpoint=False), np.exp(np.linspace(math.log(.27), math.log(3), 44, endpoint=False)), np.exp(np.linspace(math.log(3), math.log(30), 12))]           # the grid of spreads in limits.BetaBinomial


def others(everything, without):
    """mean and standard deviation of the logarithms of the spreads of the other kinds, every kind with the same weight"""
    kinds = {}
    for _, kind, _, spread, _ in everything:
        if kind != without:
            kinds.setdefault(kind, []).append(math.log(spread))
    mean = float(np.mean([np.mean(v) for v in kinds.values()]))
    return mean, math.sqrt(np.mean([np.mean((np.array(v) - mean)**2) for v in kinds.values()]))


MEANS = dict(log=0, jeffreys=.5, flat=1)                                        # density of the mean: mu^(power - 1)


def limits(model, f, spreads, delta=.05, block=200):
    """95% point of the posterior distribution of the mean, for each prior of the spread (weights on the grid) and each prior of the mean; the same steps as in limits.BetaBinomial"""
    kinds, mu, r = model.back[f], model.mu, None
    step, got = np.gradient(np.log(mu)), {(s, m): [] for s in spreads for m in MEANS}
    width = np.stack(list(spreads.values()), 1)
    for a in range(0, len(f), block):
        here = kinds[a:a + block]
        often = np.zeros((len(here), len(model.kind)), np.float32)
        np.add.at(often, (np.arange(len(here))[:, None], here), 1)
        log = (often @ model.table).reshape(len(here), len(mu), -1).astype(np.float64)
        mass = np.exp(log - log.max((1, 2))[:, None, None]) @ width             # sum over the spread
        r = np.arange(len(here))
        for i, s in enumerate(spreads):
            for name, power in MEANS.items():
                post = mass[:, :, i] * step * (mu / mu[-1])**power
                total = np.cumsum(post, 1) - post / 2
                total /= post.sum(1)[:, None]
                j = np.minimum((total < 1 - delta).sum(1), len(mu) - 1)
                lo = np.where(j > 0, total[r, np.maximum(j - 1, 0)], 0)
                w = (1 - delta - lo) / np.maximum(total[r, j] - lo, 1e-300)
                left = np.where(j > 0, np.log(mu[np.maximum(j - 1, 0)]), np.log(mu[0]) - 1)
                got[s, name].append(np.minimum(np.exp(left + w * (np.log(mu[j]) - left)), 1))
    return {f'{s} {m}': np.concatenate(v) for (s, m), v in got.items()}


def widths(mean, sd):
    k, step = WIDTH, np.gradient(WIDTH)
    return dict(any=step * (k <= 3), others=step / k * np.exp(-(np.log(k) - mean)**2 / (2 * sd * sd)))


def main():
    folder, out, rows, part, parts = Path(sys.argv[1]), Path(sys.argv[2]), [], *(map(int, sys.argv[3:5]) if len(sys.argv) > 3 else (0, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    many = tuple(map(int, sys.argv[5].split(','))) if len(sys.argv) > 5 else SITES
    everything = list(C.fleets(folder))
    for name, kind, mu, spread, draw in everything[part::parts]:
        rng = np.random.default_rng(zlib.crc32(('prior' + name).encode()))
        cap, spreads = C.library(everything, kind), widths(*others(everything, kind))
        done = set()
        for expected in EXPECTED:
            m = max(1, round(expected / mu))
            if m in done:
                continue
            done.add(m)
            hits = {g: rng.binomial(m, draw(rng, (DRAWS, g))) for g in many}
            values = np.arange(max(f.max() for f in hits.values()) + 1)
            model = L.BetaBinomial(values, np.full(len(values), m), mu)
            for g, f in hits.items():
                c = f.sum(1)
                got = dict(limits(model, f, spreads), site=R.table(int(c.max()), m, g, cap)[c], gamma=M.gamma_limit(c, m, g, cap))
                rows.append(dict(name=name, kind=kind, spread=spread, cap=cap, sites=g, trials=m, expected=expected, wrong={w: float((u < mu * (1 - 1e-9)).mean()) for w, u in got.items()},
                                 median={w: float(np.median(u) / mu) for w, u in got.items()}))
    out.write_text(json.dumps(rows))
    print(part, len(rows), 'designs; largest share wrong', {w: round(max(r['wrong'][w] for r in rows), 3) for w in rows[0]['wrong']})


if __name__ == '__main__':
    main()
