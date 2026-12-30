"""The numbers of the article, agreement of the functions with one another, and the error probability on fleets with a known mean."""
import math

import numpy as np
import pytest
from scipy.stats import beta, binom

import groupbound as gb


def test_numbers_of_the_article():
    assert gb.limit(2, 100, 12, 1.0) == pytest.approx(0.00786, abs=5e-6)
    assert gb.factor(20, 1.0) == pytest.approx(1.919, abs=5e-4)
    assert round(gb.limit(0, 100, 12, 1.0), 5) == .00291 and round(gb.zero(100, 12, 1.0) * 1200, 2) == 3.49
    assert round(gb.zero(1e9, 10, 1.0) * 1e10, 2) == 3.65                       # ten sites, spread as large as the mean: 3.65 in place of 3
    assert [gb.plan(k, 2) for k in (.5, 1, 1.5, 2)] == [9, 29, 61, 106]
    assert [gb.plan(k, 3) for k in (.5, 1, 1.5, 2)] == [5, 14, 29, 50]
    assert [gb.fewest_sites(k) for k in (.5, 1, 1.5, 2)] == [2, 5, 9, 14]


@pytest.mark.parametrize("sites,k,trials", [(5, .5, 20), (12, 1., 100), (30, 1.5, 1000), (50, 2., 7)])
def test_no_failure_is_the_closed_form_and_exact(sites, k, trials):
    a = gb.limit(0, trials, sites, k)
    assert a == pytest.approx(gb.zero(trials, sites, k), rel=1e-6)
    share = 1 / (1 + k * k)
    assert (1 - share + share * (1 - a / share)**trials)**sites == pytest.approx(.05, rel=1e-5)


def test_raised_cap():
    assert gb.raised([.1, .1, .1], .5) == .5 and gb.raised([0, 0, 0], .5) == .5
    assert gb.raised([0, 0, 0, .4], .5) == pytest.approx(2)
    assert gb.factor(10, gb.raised([0, 0, 0, 0, 0, .1, .1, .1, .1, .1], .5)) > gb.factor(10, .5)


def test_no_spread_is_the_binomial_limit():
    for trials, sites in ((100, 10), (20, 7)):
        assert gb.zero(trials, sites, 0.) == pytest.approx(beta.ppf(.95, 1, trials * sites), rel=1e-9)
    assert gb.factor(8, 0.) == 1


def test_the_limit_rises_with_failures_and_spread_and_falls_with_sites():
    v = [gb.limit(c, 50, 15, 1.) for c in range(6)]
    assert all(np.diff(v) > 0)
    assert all(np.diff([gb.limit(1, 50, 15, k) for k in (0, .5, 1, 1.5)]) > 0)
    assert all(np.diff([gb.limit(1, 50, g, 1.) for g in (8, 12, 20, 40)]) < 0)


def test_uneven_trials():
    assert gb.limit_uneven(3, [60] * 14, .8) == pytest.approx(gb.limit(3, 60, 14, .8), rel=1e-4)
    a = gb.limit_uneven(0, [10, 200, 30, 400, 80, 90, 100, 60], .7)
    share = 1 / (1 + .49)
    assert np.prod([1 - share + share * (1 - a / share)**m for m in (10, 200, 30, 400, 80, 90, 100, 60)]) == pytest.approx(.05, rel=1e-5)


@pytest.mark.parametrize("c", [0, 1, 3, 8])
def test_error_in_the_worst_fleet(c):
    sites, trials, k = 12, 40, 1.
    a = gb.limit(c, trials, sites, k)
    many = np.arange(sites + 1)
    wrong = (binom.pmf(many, sites, 1 / (1 + k * k)) * binom.cdf(c, many * trials, a * (1 + k * k))).sum()
    assert wrong <= .05 + 1e-7
    assert c or wrong == pytest.approx(.05, abs=1e-6)


def test_error_in_a_gamma_fleet_and_in_a_fleet_with_few_bad_sites():
    rng, sites, trials, mu = np.random.default_rng(1), 10, 300, .01
    table = [gb.limit(c, trials, sites, 1.5) for c in range(40)]
    for p in (rng.gamma(1 / 1.5**2, mu * 1.5**2, (20000, sites)), np.where(rng.random((20000, sites)) < .1, mu * 5.5, mu * .5)):
        c = rng.binomial(trials, np.minimum(p, 1)).sum(1)
        assert np.mean([table[i] < mu if i < 40 else False for i in c]) <= .05


def test_measured_losses():
    rng, k, sites = np.random.default_rng(2), 1., 15
    x = np.where(rng.random((40000, sites)) < .5, 0, .2)                        # half of the sites have no loss: the worst fleet of spread 1, mean 0.1
    assert (x.mean(1) * gb.factor(sites, k) < .1 * (1 - 1e-9)).mean() <= .05
    assert math.isinf(gb.factor(4, 1.))                                          # too few sites
