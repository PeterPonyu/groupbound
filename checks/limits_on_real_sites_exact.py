"""The shares of wrong limits in records/limits_on_real_sites.json, calculated exactly:  python -B checks/limits_on_real_sites_exact.py  (about 20 seconds)

Instead of random draws it adds up the multinomial probabilities of all compositions of the sample. For the recordings all seven counts are enumerated (up to 20 sites); for the plants
the counts of the five plants with failures (at most eight such draws among up to 40 sites, the rest has a probability below 0.0005), which decide the t limit and the mean test."""
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import beta, t as student

ROOT = Path(__file__).resolve().parents[1]


def compositions(parts, total):
    """all vectors of `parts` counts that add up to `total`"""
    bars = np.array(list(itertools.combinations(range(total + parts - 1), parts - 1)), int).reshape(-1, parts - 1)
    return np.diff(np.column_stack([np.full(len(bars), -1), bars, np.full(len(bars), total + parts - 1)]), axis=1) - 1


def level(m, g, cap):
    """root of  m = a (1 - lam/3) - sqrt(2 cap lam a (1 - a))  on (m, 1/2] by bisection; 1 if there is none"""
    lam = math.log(20) / g
    f = lambda a: a * (1 - lam / 3) - np.sqrt(2 * cap * lam * a * (1 - a)) - m                     # noqa: E731
    lo, hi = m.copy(), np.full_like(m, 0.5)
    none = f(hi) < 0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = np.where(f(mid) < 0, mid, lo), np.where(f(mid) < 0, hi, mid)
    return np.where(none, 1.0, hi)


def wrong(counts, p, x, g, cap, mu):
    logp = gammaln(g + 1) - gammaln(counts + 1).sum(1) + (counts * np.log(p)).sum(1)
    w = np.exp(logp)
    m = counts @ x / g
    s = np.sqrt(np.maximum((counts @ x**2 - g * m**2) / (g - 1), 0))
    return w, float(w[m + student.ppf(0.95, g - 1) * s / math.sqrt(g) < mu - 1e-12].sum()), float(w[level(m, g, cap) < mu - 1e-12].sum())


first = json.loads((ROOT / "records/limits_on_real_sites.json").read_text())
streets = json.loads((ROOT / "records/street_recordings.json").read_text())["detectors"]
worst = 0
for d in ("SDP", "FRCNN", "DPM"):
    n = np.array(streets[d]["labelled"], float)
    f = n - np.array(streets[d]["found"])
    x = f / n
    for g in (3, 5, 7, 10, 15, 20):
        c = compositions(7, g)
        w, a, b = wrong(c, np.full(7, 1 / 7), x, g, 0.2, x.mean())
        q = float(w[beta.ppf(0.95, c @ f + 1, c @ (n - f)) < x.mean()].sum())
        j = first[d]["sites"].index(g)
        got = [first[d]["wrong"][k][j] for k in ("t", "pooled", "mean")]
        worst = max(worst, *(abs(u - v) for u, v in zip((a, q, b), got)))
        print(d, g, "exact: t %.4f pooled %.4f mean %.4f" % (a, q, b), " drawn:", got, " sum", round(float(w.sum()), 9))
rows = [r.split(",") for r in (ROOT / "examples/feedwater_plants.csv").read_text().splitlines() if not r.startswith("#")][1:]
share = np.array([int(r[2]) / int(r[3]) for r in rows])
x = np.append(share[share > 0], 0.0)
for g in (3, 5, 7, 10, 15, 20, 30, 40):
    c = np.concatenate([compositions(5, k) for k in range(min(g, 8 if g < 30 else 9) + 1)])
    c = np.column_stack([c, g - c.sum(1)])
    w, a, b = wrong(c, np.append(np.full(5, 1 / 68), 63 / 68), x, g, first["plants"]["cap"], share.mean())
    j = first["plants"]["sites"].index(g)
    worst = max(worst, abs(a - first["plants"]["wrong"]["t"][j]), abs(b - first["plants"]["wrong"]["mean"][j]))
    print("plants", g, "exact: t %.4f mean %.4f" % (a, b), " drawn:", first["plants"]["wrong"]["t"][j], first["plants"]["wrong"]["mean"][j], " sum", round(float(w.sum()), 6))
print("largest difference", round(worst, 4))
assert worst < 0.005
