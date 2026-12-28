"""How many sites a demonstration needs, and an example with ten sites.   python -B checks/number_of_sites.py   (about 40 seconds)

Everything comes from closed formulas and from the bounds of groupbound.py. Writes records/number_of_sites.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import groupbound as gb  # noqa: E402

DELTA, LEVELS, CAPS = 0.05, (0.25, 0.1, 0.05, 0.01), (0.01, 0.02, 0.05, 0.1, 0.2, 1.0)


def spotless(level, cap, delta):
    """The smallest number of sites at which a sample without any loss demonstrates the level."""
    g = 1
    while (1 + level / (cap * (1 - level))) ** -g > delta:
        g += 1
    return g


def needed(level, cap, margin, delta):
    """(a, b): with fewer than a sites no test can promise a certificate at this margin, with b sites one of our tests does.
    A test may ignore some sites, so one excluded number of sites excludes all smaller ones, and one success serves all larger ones."""
    seen = {}

    def at(g):
        if g not in seen:
            seen[g] = gb.bounds(level, cap, g, delta)
        return seen[g]

    def first(key):                                         # doubling and bisection, then every number of sites near the border
        low, high = 0, 1
        while getattr(at(high), key) > margin:
            low, high = high, 2 * high
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if getattr(at(middle), key) > margin else (low, middle)
        near = range(max(1, high - 3 - high // 25), high + 4 + high // 25)
        if key == "upper":
            return min(g for g in near if at(g).upper <= margin)
        return 1 + max((g for g in near if at(g).lower > margin), default=0)
    enough = first("upper")
    return dict(at_least=first("lower"), enough=enough, test=at(enough).rule)


def sites_for_the_mean_test(level, cap, margin, delta, kappa=1.0):
    """The number of sites from which on the mean test has at most this margin; kappa = sqrt(p/(1-p)) for a certificate with probability p."""
    big, v = math.log(1 / delta), cap * level * (1 - level)
    a, b = (math.sqrt(2 * big) + kappa) * math.sqrt(v), level * big / 3
    return math.ceil(((a + math.sqrt(a * a + 4 * margin * b)) / (2 * margin)) ** 2)


def running_example():
    """Level 0.25, cap 0.1, error probability 0.05, ten sites."""
    a, r, d, g = 0.25, 0.1, 0.05, 10
    v, L, lam, x = r * a * (1 - a), math.log(1 / d), math.log(1 / d) / g, (2 * d) ** (-1 / g) - 1
    shift, sd = math.sqrt(2 * v * lam) + a * lam / 3, math.sqrt(v / g)

    def capped(v):                                          # the limit M of a counted gain and the average m_0 that is needed
        c = lam / 3
        M = (math.sqrt(2 * v * lam) + math.sqrt(v / g) + 0.5 * math.sqrt(v * (3 - lam) / lam)) / (1 - c)
        return dict(cap_of_gains=M, needed_gain=math.sqrt(2 * v * lam) + c * M)

    def margins(v, lam, G):
        L = lam * G
        return dict(mean=math.sqrt(2 * v * lam) + a * lam / 3 + math.sqrt(v / G),
                    capped=math.sqrt(v * lam) * ((math.sqrt(2) + L ** -0.5) / (1 - lam / 3) + 1 / math.sqrt(3 - lam)),
                    count=math.sqrt(v) * (math.sqrt(4 * math.exp(lam) - 1) + math.sqrt(2 * lam / math.log(2) + 3)))
    out = dict(level=a, cap=r, delta=d, sites=g, largest_sd=math.sqrt(v), odds=x, explicit=gb.explicit_bound(a, r, g, d),
               mean_test=dict(threshold=a - shift, margin=shift + sd, promised_up_to=a - shift - sd),
               capped_test=capped(v), margins=margins(v, lam, g),
               margins_at_cap_001=margins(0.01 * a * (1 - a), lam, g), capped_test_at_cap_001=capped(0.01 * a * (1 - a)),
               error_at_twice_the_variance=math.sqrt(d))
    for G in (10, 50):
        b = gb.bounds(a, r, G, d)
        lamG = L / G
        nine = math.sqrt(2 * v * lamG) + a * lamG / 3 + 3 * math.sqrt(v / G)
        out[f"sites_{G}"] = dict(no_test_above=a - b.lower, promised_up_to=a - b.upper, test=b.rule, promised_with_09_up_to=a - nine)
    # a population with the mean 0.25 and one bad site in five
    good, bad, share = 0.182, 0.522, 0.2
    mean, var = (1 - share) * good + share * bad, share * (1 - share) * (bad - good) ** 2
    chance = (1 - share) ** g
    error = 0.0                                             # of a one-sided t test at level 0.05 in this population
    for k in range(g + 1):
        m = good + k / g * (bad - good)
        s = math.sqrt(k * (g - k) / (g * (g - 1))) * (bad - good)
        if m + student.ppf(1 - d, g - 1) * s / math.sqrt(g) < a:
            error += math.comb(g, k) * share**k * (1 - share) ** (g - k)
    out["bad_population"] = dict(good=good, bad=bad, share=share, mean=mean, sd=math.sqrt(var), chance_of_no_bad_site=chance, most_certified=d / chance,
                                 margin=a - good, error_of_the_t_test=error)
    # without a cap
    out["no_cap"] = dict(margin=(1 - a) * x, no_test_above=a - (1 - a) * x, seven_sites_margin=(1 - a) * ((2 * d) ** (-1 / 7) - 1),
                         loss_factor=(1 - a) * x / out["explicit"])
    # planning: the mean test at the level 0.1 with the cap 0.1 and a true mean of 0.05; scale factors for smaller error probabilities
    out["mean_test_sites_level_01_cap_01"] = {p: sites_for_the_mean_test(0.1, 0.1, 0.05, d, k) for p, k in (("0.5", 1.0), ("0.9", 3.0))}
    from_trials = lambda corr, m: corr + (1 - corr) / m                                            # the cap for m trials per site  # noqa: E731
    out["demands"] = dict(classical=spotless(0.01, 1.0, d), plants_if_all_alike=math.ceil(math.log(d) / (50 * math.log(0.99))),
                          **{f"correlation_{c}": dict(cap=from_trials(c, 50), plants=spotless(0.01, from_trials(c, 50), d)) for c in (0.0, 0.03)})
    out["trials_per_site"] = math.sqrt(100 * 0.95 / 0.05)                                          # classical optimum, a site as dear as 100 trials
    out["sd_level_001_cap_01"] = math.sqrt(0.1 * 0.01 * 0.99)
    out["factor_001"], out["factor_0001"] = math.log(50) / math.log(10), math.log(500) / math.log(10)
    return out


def main():
    table = {}
    for level in LEVELS:
        table[str(level)] = {str(c): dict(spotless=spotless(level, c, DELTA), **needed(level, c, level / 2, DELTA)) for c in CAPS}
        print(level, {c: (e["spotless"], e["at_least"], e["enough"], e["test"]) for c, e in table[str(level)].items()}, flush=True)
    out = dict(delta=DELTA, table=table, running_example=running_example())
    (HERE.parent / "records/number_of_sites.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["running_example"], indent=1))


if __name__ == "__main__":
    main()
