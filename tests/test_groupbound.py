import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

import groupbound as gb

RECORDS = Path(__file__).resolve().parents[1] / "records"
DESIGNS = [(0.25, 0.1, 6, 0.05), (0.5, 0.5, 12, 0.05), (0.1, 0.02, 20, 0.01), (0.25, 0.05, 40, 0.1), (0.3, 0.01, 4, 0.001), (0.5, 1.0, 9, 0.1), (0.05, 0.05, 150, 0.01)]


def chance(rule, clusters, low, high, share):
    """Exact probability that the rule certifies if a cluster has the loss `high` with probability `share` and otherwise `low`."""
    k = np.arange(clusters + 1)
    weight = binom.pmf(k, clusters, share)
    return sum(w * float(rule.probability(np.repeat([low, high], [clusters - n, n]))) for n, w in zip(k, weight) if w > 1e-14)


def two_points(mean, variance):
    """Laws on two points of [0, 1] with this mean and with the largest variance up to `variance` that fits."""
    for share in np.concatenate([np.geomspace(1e-4, 0.5, 14), 1 - np.geomspace(1e-4, 0.4, 13)]):
        spread = min(math.sqrt(variance / (share * (1 - share))), mean / share, (1 - mean) / (1 - share))
        yield max(mean - share * spread, 0.0), min(mean + (1 - share) * spread, 1.0), share


@pytest.mark.parametrize("design", DESIGNS)
def test_every_rule_keeps_its_level_and_its_power(design):
    alpha, rho, clusters, delta = design
    for rule in gb.rules(*design):
        for mean in (alpha, 1.2 * alpha):
            assert max(chance(rule, clusters, *law) for law in two_points(mean, rho * mean * (1 - mean))) <= delta * (1 + 1e-9), rule.name
        mean = alpha - rule.margin * (1 + 1e-9)
        if mean > 0:
            assert min(chance(rule, clusters, *law) for law in two_points(mean, rho * mean * (1 - mean))) >= 0.5 - 1e-9, rule.name
    if gb.explicit_bound(*design) < math.inf:
        assert any(rule.probability(np.zeros(clusters)) >= 0.5 - 1e-9 for rule in gb.rules(*design))


@pytest.mark.parametrize("design", DESIGNS)
def test_the_smallest_margin_lies_between_d_and_four_d(design):
    b = gb.bounds(*design)
    assert b.lower == math.inf or b.explicit <= b.lower <= b.upper * (1 + 1e-9) and b.upper <= 4 * b.explicit


def test_the_bounds_are_those_of_the_record():
    rows = json.loads((RECORDS / "practical_levels.json").read_text())["rows"]
    for q in rows[::29]:
        b = gb.bounds(q["alpha"], q["rho"], q["G"], q["delta"])
        assert (b.explicit, b.lower, b.upper) == pytest.approx((q["D"], q["lower"], q["upper"]), rel=1e-9)


def test_an_impossible_design():
    """Five clusters with a cap of 1/2 cannot certify a mean below 0.05 at the level 0.001, not even if every loss is 0."""
    assert gb.bounds(0.05, 0.5, 5, 0.001) == (math.inf, math.inf, math.inf, None)
    assert not gb.certify(np.zeros(5), 0.05, 0.5, 0.001) and not gb.certify(np.zeros(5), 0.05, 0.5, 0.001, np.random.default_rng(0))


def test_certify():
    low, high = np.full(20, 0.05), np.full(20, 0.24)
    assert gb.certify(low, 0.25, 0.05, 0.05) and not gb.certify(high, 0.25, 0.05, 0.05)
    drawn = [gb.certify(np.full(12, 0.17), 0.5, 1.0, 0.05, np.random.default_rng(seed)) for seed in range(40)]
    assert any(drawn) and not all(drawn)                                                      # here the best test tosses a coin
    for wrong in (dict(alpha=0.6), dict(rho=0), dict(delta=0.2)):
        with pytest.raises(ValueError):
            gb.certify(low, **{"alpha": 0.25, "rho": 0.05, "delta": 0.05, **wrong})
    with pytest.raises(ValueError):
        gb.certify([0.1, 1.2], 0.25, 0.1, 0.05)


def test_the_upper_confidence_bound_covers_the_mean():
    """One cluster in five is bad. With 15 clusters none is seen in 3.5% of the samples, and the bound must allow for that."""
    p, low, high = 0.2, 0.05, 0.45
    mean, rho = low + p * (high - low), p * (1 - p) * (high - low) ** 2
    rho /= mean * (1 - mean)
    covered = sum(binom.pmf(k, 15, p) for k in range(16) if gb.upper_confidence_bound(np.repeat([low, high], [15 - k, k]), rho, 0.05, step=0.02) >= mean)
    assert covered >= 0.95
    assert gb.upper_confidence_bound(np.full(30, 0.45), 0.5, 0.05, step=0.05) == 1.0


def test_the_rounded_test_is_exact():
    x = np.array([0.2, 0.7, 0.5])
    direct = [0.0] * 4
    for ones in itertools.product((0, 1), repeat=3):
        direct[sum(ones)] += np.prod(np.where(ones, x, 1 - x))
    assert gb._rounded(x, 0, 0.5) == pytest.approx(direct[0] + direct[1] / 2)
    assert gb._rounded(x, -1, 0.5) == pytest.approx(direct[0] / 2) and gb._rounded(x, 3, 0.5) == pytest.approx(1)
