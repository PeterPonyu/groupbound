"""The worked example from nuclear plants: what six failures to start in 1,993 demands at 68 plants demonstrate about the mean failure probability.

    python -B examples/feedwater_plants.py          reads feedwater_plants.csv and writes records/feedwater_plants.json (a few seconds)

One plant is one site, and its loss is the share of its demands that failed. Given its failure probability P, a plant with m demands shows a share with mean P and
variance P(1 - P)/m. The mean share over the plants is therefore the mean failure probability. If the variance of P is at most rho_bar mu (1 - mu) and the numbers of
demands do not depend on P, the average variance of the shares is at most rho mu (1 - mu) with rho = rho_bar + (1 - rho_bar) times the average of 1/m, and the mean test
holds with this cap. If the numbers may depend on P, the largest 1/m takes the place of the average.
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import betaln, gammaln
from scipy.stats import beta, chi2, norm

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import groupbound as gb  # noqa: E402
from street_recordings import certified_level, spotless_level  # noqa: E402

DELTA = 0.05
FIT = (0.137, 36.34)                                                           # beta distribution fitted to these plants: NUREG/CR-6823, Section 8.2.5.2
OTHER = {"turbine-driven trains, failure to start": (4.2, 153.1), "turbine-driven trains, out for maintenance": (0.6, 70.4),
         "feed control and injection, failure to operate": (0.4, 97.1)}      # NUREG/CR-5500 Vol. 1, Table 4, independent failures with variation between plants
WITH_COMMON_CAUSE = (0.1, 14.2)                                                # the same table, motor-driven trains, all ten failures to start


def spread(a, b):
    """Variance of a beta distribution divided by the largest variance possible at its mean."""
    return 1 / (a + b + 1)


def table():
    with open(HERE / "feedwater_plants.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    return [r["plant"] for r in rows], [r["station"] for r in rows], np.array([int(r["failures"]) for r in rows]), np.array([int(r["demands"]) for r in rows])


def printed_tests(x, level, cap, delta):
    """The three tests in closed form: does each certify, and its margin."""
    g, v, big = len(x), cap * level * (1 - level), math.log(1 / delta)
    lam, root = big / g, math.sqrt(2 * cap * level * (1 - level) * big / g)
    limit = (root + math.sqrt(v / g) + math.sqrt(v * (3 - lam) / lam) / 2) / (1 - lam / 3)
    j = math.floor(g / (lam / math.log(2) + 2))
    a = math.sqrt((4 if j else 1) * math.exp(lam) - 1)
    return dict(mean=(x.mean() <= level - root - level * lam / 3, root + level * lam / 3 + math.sqrt(v / g)),
                capped=(np.minimum(level - x, limit).mean() >= root + lam * limit / 3,
                        math.sqrt(v * lam) * ((math.sqrt(2) + big**-0.5) / (1 - lam / 3) + 1 / math.sqrt(3 - lam))),
                count=((x > level - a * math.sqrt(v)).sum() <= j, math.sqrt(v) * (math.sqrt(4 * math.exp(lam) - 1) + math.sqrt(2 * lam / math.log(2) + 3))))


def lowest_levels(x, cap, delta):
    """For each printed test the level from which on it certifies, on a grid with steps of 0.0001 of the level; None if there is none up to 1/2."""
    grid = np.exp(np.arange(math.log(x.mean()), math.log(0.5), 1e-4))
    holds = {k: np.array([printed_tests(x, a, cap, delta)[k][0] for a in grid]) for k in ("mean", "capped", "count")}
    out = {}
    for k, h in holds.items():
        refused = np.flatnonzero(~h)
        out[k] = None if len(refused) and refused[-1] == len(grid) - 1 else float(grid[refused[-1] + 1] if len(refused) else grid[0])
    return out


# ------------------------------------------------------------------ the model with a beta distribution
def minus_log_likelihood(x, m, mean, r):
    a, b = mean * (1 / r - 1), (1 - mean) * (1 / r - 1)
    return -float((betaln(x + a, m - x + b) - betaln(a, b)).sum())


def model(x, m, delta):
    """Maximum likelihood and one-sided limits for the spread and for the mean from the profile likelihood."""
    best = minimize(lambda t: minus_log_likelihood(x, m, *(1 / (1 + np.exp(-t)))), [-5.5, -3.5], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=4000))
    mean, r = 1 / (1 + np.exp(-best.x))
    drop = norm.isf(delta) ** 2 / 2

    def over_mean(s):
        return minimize_scalar(lambda t: minus_log_likelihood(x, m, math.exp(t), s), bounds=(-9, -1), method="bounded", options=dict(xatol=1e-11)).fun

    def over_spread(mu):
        return min(minimize_scalar(lambda t: minus_log_likelihood(x, m, mu, 1 / (1 + math.exp(-t))), bounds=b, method="bounded", options=dict(xatol=1e-11)).fun
                   for b in ((-12, -4), (-5, 0), (-1, 3)))
    return dict(a=mean * (1 / r - 1), b=(1 - mean) * (1 / r - 1), mean=mean, spread=r, largest_spread=brentq(lambda s: over_mean(s) - best.fun - drop, r, 0.9),
                largest_mean=brentq(lambda mu: over_spread(mu) - best.fun - drop, mean, 0.2))


# ------------------------------------------------------------------ how often the pooled limit is too low
def pooled_limit(failures, demands, delta):
    return beta.ppf(1 - delta, failures + 1, demands - failures)


def error_of_pooling(one_plant, m, mean, delta):
    """P(the pooled limit is below the true mean); one_plant(n) is the distribution of the failures at a plant with n demands."""
    total = np.ones(1)
    for n in m:
        total = np.convolve(total, one_plant(int(n)))[:60]
    return float(total[[pooled_limit(k, m.sum(), delta) < mean for k in range(60)]].sum())


def beta_plants(a, b):
    def f(n):
        k = np.arange(n + 1)
        return np.exp(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + betaln(k + a, n - k + b) - betaln(a, b))
    return f


def two_kinds(share, p):
    """A share of the plants fails with probability p on each demand, the others never."""
    def f(n):
        k = np.arange(n + 1)
        return share * np.exp(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p)) + (1 - share) * (k == 0)
    return f


def main():
    names, stations, failures, demands = table()
    g, x = len(names), failures / demands
    assert (g, len(set(names)), failures.sum(), demands.sum()) == (68, 68, 6, 1993)
    average, noise, smallest, r = float(x.mean()), float((1 / demands).mean()), int(demands.min()), spread(*FIT)
    pooled = failures.sum() / demands.sum()
    statistic = float(((failures - demands * pooled) ** 2 / (demands * pooled * (1 - pooled))).sum())
    fit = model(failures, demands, DELTA)
    high = math.ceil(fit["largest_spread"] * 100) / 100
    caps = {k: s + (1 - s) * n for k, s, n in (("fitted", r, noise), ("largest", high, noise), ("fitted, smallest number of demands", r, 1 / smallest), ("unlimited demands", r, 0))}
    levels = {k: certified_level(average, g, c, DELTA) for k, c in caps.items()}
    failed = failures > 0
    out = dict(delta=DELTA, plants=g, failures=int(failures.sum()), demands=int(demands.sum()), fewest_demands=smallest, most_demands=int(demands.max()),
               median_demands=float(np.median(demands)), harmonic_mean=1 / noise, average_share=average,
               with_failures={n: [int(a), int(b)] for n, a, b in zip(names, failures, demands) if a}, median_demands_with_failures=float(np.median(demands[failed])),
               average_of_reciprocals=noise, the_same_weighted_by_the_shares=float((x / demands).sum() / x.sum()),
               equal_probabilities=dict(statistic=statistic, degrees=g - 1, p_value=float(chi2.sf(statistic, g - 1))),
               pooled_limit=float(pooled_limit(failures.sum(), demands.sum(), DELTA)), published_fit=dict(a=FIT[0], b=FIT[1], spread=r), fit=fit, largest_spread_used=high,
               caps=caps, certified_level=levels, no_failure_at_all={k: spotless_level(g, c, DELTA) for k, c in caps.items()},
               other_tests=dict(cap=caps["fitted"], levels=lowest_levels(x, caps["fitted"], DELTA),
                                margins={k: float(v[1]) for k, v in printed_tests(x, levels["fitted"], caps["fitted"], DELTA).items()}))
    # without a cap: one demand is drawn at random from every plant, and the classical pass/fail test is applied to the 68 results
    out["no_cap"] = dict(level=1 - DELTA ** (1 / g), chance_of_no_failure=float(np.prod(1 - x)), mean_test=certified_level(average, g, 1, DELTA))
    # below this level no test can promise a certificate, if the true mean is the average share and every plant has unlimited demands
    out["out_of_reach"] = dict(formula=brentq(lambda a: a - gb.explicit_bound(a, r, g, DELTA) - average, average, 0.05, xtol=1e-12),
                               computed=brentq(lambda a: a - gb.bounds(a, r, g, DELTA).lower - average, 1.2 * average, 0.05, xtol=1e-9))
    out["fewer_plants"] = {str(n): dict(level=certified_level(average, n, caps["fitted"], DELTA), chance_of_no_failure=math.comb(g - int(failed.sum()), n) / math.comb(g, n))
                           for n in (10, 20)}
    # stations instead of plants
    group = defaultdict(lambda: np.zeros(2, int))
    for s, a, b in zip(stations, failures, demands):
        group[s] += (a, b)
    a, b = np.array(list(group.values())).T
    cap = r + (1 - r) * float((1 / b).mean())
    out["stations"] = dict(number=len(group), average_share=float((a / b).mean()), harmonic_mean=1 / float((1 / b).mean()), cap=cap, level=certified_level(float((a / b).mean()), len(group), cap, DELTA),
                           with_failures={s: [int(v[0]), int(v[1])] for s, v in group.items() if v[0]})
    share, p = 1 / 12, 0.029
    out["error_of_pooling"] = dict(fitted=error_of_pooling(beta_plants(*FIT), demands, FIT[0] / sum(FIT), DELTA), two_kinds=error_of_pooling(two_kinds(share, p), demands, share * p, DELTA),
                                   two_kinds_share=share, two_kinds_probability=p, two_kinds_spread=share * (1 - share) * p**2 / (share * p * (1 - share * p)))
    out["other_spreads"] = {k: spread(*v) for k, v in OTHER.items()} | {"motor-driven trains with common causes": spread(*WITH_COMMON_CAUSE)}
    (HERE.parent / "records/feedwater_plants.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
