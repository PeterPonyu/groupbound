"""Certify that a mean loss is below a level, from a few independent clusters.

A cluster (a hospital, a user, a task) gives one number in [0, 1], its mean loss. The clusters are independent draws from one law with mean mu
and a variance of at most rho * mu * (1 - mu). A certificate says that mu is below alpha; it is wrong with probability at most delta.

    certify(losses, alpha, rho, delta)              True if the mean loss is certified to be below alpha
    upper_confidence_bound(losses, rho, delta)      a level that the mean loss exceeds with probability at most delta
    bounds(alpha, rho, clusters, delta)             how far below alpha the mean must lie before a test can say so

The margin of a test is the distance below alpha at which it certifies with probability at least 1/2.
"""
from __future__ import annotations

import math
from typing import Callable, NamedTuple

import numpy as np
from scipy.stats import beta, binom

__version__ = "1.1.0"
LN2 = math.log(2)


class Rule(NamedTuple):
    """A test. `probability` takes the array of cluster means and returns the probability of a certificate: 0 or 1, unless the test is randomised."""

    name: str
    margin: float
    probability: Callable
    randomised: bool = False


class Bounds(NamedTuple):
    """Bounds on the smallest margin that any test can reach. All are infinite if no test certifies even a mean of 0 with probability 1/2."""

    explicit: float      # the formula D; the smallest margin lies between D and 4 D
    lower: float         # the larger of two_point_bound() and rare_cluster_bound()
    upper: float         # the smallest margin of the tests in rules()
    rule: str | None     # the test that reaches it


def explicit_bound(alpha, rho, clusters, delta):
    """The lower bound D in closed form."""
    _check(alpha, rho, clusters, delta)
    v, x = rho * alpha * (1 - alpha), math.expm1(-math.log(2 * delta) / clusters)
    if v * x > alpha**2:
        return math.inf
    return max(min(math.sqrt(v * x), (1 - alpha) * x), math.sqrt(v * -math.log(4 * delta) / clusters))


def bounds(alpha, rho, clusters, delta):
    """Lower and upper bounds on the smallest margin for a design."""
    explicit = explicit_bound(alpha, rho, clusters, delta)
    if explicit == math.inf:
        return Bounds(math.inf, math.inf, math.inf, None)
    best = min(rules(alpha, rho, clusters, delta), key=lambda rule: rule.margin)
    lower = max(explicit, two_point_bound(alpha, rho, clusters, delta), rare_cluster_bound(alpha, rho, clusters, delta))
    return Bounds(explicit, lower, best.margin, best.name)


def certify(losses, alpha, rho, delta, rng=None):
    """True if the mean loss is certified to be below alpha.

    The test with the smallest margin is used. This choice depends on the design (alpha, rho, delta, number of clusters) and not on the losses.
    Two of the tests toss a coin; they are considered only if a numpy random generator is given.
    """
    x = _losses(losses)
    rule = _best(alpha, rho, len(x), delta, rng is not None)
    p = float(rule.probability(x))
    return bool(p >= 1 or (rng is not None and rng.random() < p))


def upper_confidence_bound(losses, rho, delta, step=0.005):
    """A multiple of `step` that the mean loss exceeds with probability at most delta, or 1 if the losses allow no bound up to 1/2."""
    x, levels = _losses(losses), np.arange(1, round(0.5 / step) + 1) * step
    refused = [k for k, a in enumerate(levels) if _best(a, rho, len(x), delta, False).probability(x) < 1]
    if not refused:
        return float(levels[0])
    return float(levels[refused[-1] + 1]) if refused[-1] + 1 < len(levels) else 1.0          # one step more covers the means between two levels


# ---------------------------------------------------------------------------------------------------------------- the tests
def rules(alpha, rho, clusters, delta):
    """All tests for a design. Each certifies with probability at most delta if the mean is alpha or more."""
    _check(alpha, rho, clusters, delta)
    G, v, L = clusters, rho * alpha * (1 - alpha), math.log(1 / delta)
    sd, out = math.sqrt(v / G), []

    # the plain mean, with Cantelli's and with Bernstein's inequality
    cantelli, bernstein = sd * math.sqrt(1 / delta - 1), math.sqrt(2 * v * L / G) + alpha * L / (3 * G)
    out.append(Rule("mean, Cantelli", cantelli + sd, lambda x: x.mean() <= alpha - cantelli))
    out.append(Rule("mean, Bernstein", bernstein + sd, lambda x: alpha - x.mean() >= bernstein))

    # the number of clusters above a threshold, with exact binomial tails
    j = np.arange(min(G, 400))
    p, q = beta.isf(delta, j + 1, G - j) * (1 + 1e-13), beta.isf(0.5, j + 1, G - j) * (1 - 1e-13)
    j, p, q = j[p < 1], p[p < 1], q[p < 1]
    if len(j):
        margins = math.sqrt(v) * (np.sqrt(p / (1 - p)) + np.sqrt((1 - q) / q))
        i = int(np.argmin(margins))
        threshold = alpha - math.sqrt(v * p[i] / (1 - p[i]))
        out.append(Rule("count", float(margins[i]), lambda x: (x > threshold).sum() <= j[i]))

    # a sum of Catoni's function, centred half-way between the two means
    share = (L + LN2) / G
    if share < 1:
        eta = 2 * math.sqrt(share / (1 - share))
        scale, centre = eta / 2 / (1 + eta**2 / 4) / math.sqrt(v), alpha - eta * math.sqrt(v) / 2
        out.append(Rule("Catoni sum", eta * math.sqrt(v), lambda x: _catoni(scale * (centre - x)).sum() >= (L - LN2) / 2))

    # the mean of the gains alpha - x, each capped at tau, with Bennett's inequality
    def capped(t):
        u = math.exp(t)
        h = (1 + u) * math.log1p(u) - u
        b = 1 + u * math.sqrt(L / h)
        room = math.sqrt(h / L) - b / G
        return sd * (b + 1 / (4 * room)) if room > 0 else math.inf
    t, margin = _minimise(capped, -4, 20)
    if margin < math.inf:
        u = math.exp(t)
        tau = math.sqrt(v * G * ((1 + u) * math.log1p(u) - u) / L)
        out.append(Rule("capped gains", margin, lambda x: np.minimum(alpha - x, tau).mean() >= u * v / tau))

    # a one-sided sum, centred at the mean of the alternative
    def one_sided(t):
        c = math.exp(t)
        m = L + 2 * c**2 + 2.5 * c
        room = 1 - 4 * m / (3 * G)
        return sd * m / c / (1 + math.sqrt(room)) if room > 0 else math.inf
    t, shift = _minimise(one_sided, -3, 3)
    if shift < math.inf:
        c = math.exp(t)
        out.append(Rule("one-sided sum", shift, lambda x: _one_sided(c / math.sqrt(G * v) * (x - alpha + shift)).sum() <= 2 / 3 * c**2 + 2.5 * c))

    # every loss is rounded to 0 or 1 with its own value as the probability of 1; then the most powerful test for a binomial count
    below, extra = _binomial_test(G, delta, np.array([alpha]))
    mean, enough = _largest_mean(G, below, extra, np.array([alpha]))
    if enough[0]:
        out.append(Rule("binomial after rounding", float(alpha - mean[0]), lambda x: _rounded(x, int(below[0]), float(extra[0])), True))

    # certify only if every loss is 0
    log_certain = math.log(delta) + G * math.log1p(alpha**2 / v)
    if log_certain >= -LN2:
        chance = math.exp(min(0.0, log_certain))
        out.append(Rule("all losses zero", alpha, lambda x: chance * (x == 0).all(), chance < 1))
    return out


def _best(alpha, rho, clusters, delta, randomised):
    return min((r for r in rules(alpha, rho, clusters, delta) if randomised or not r.randomised), key=lambda rule: rule.margin)


def _catoni(u):
    return np.sign(u) * np.log1p(np.abs(u) + u**2 / 2)


def _one_sided(u):
    u = np.minimum(u, 0.75)
    return -np.log(1 - 2 * u + 4 / 3 * u**2)


def _rounded(x, below, extra):
    """P(K <= below) + extra * P(K = below + 1) for the number K of ones among independent coins with probabilities x."""
    chance = np.ones(1)
    for loss in x:
        chance = np.append(chance, 0) * (1 - loss) + np.append(0, chance) * loss
    return chance[:below + 1].sum() + (extra * chance[below + 1] if below + 1 < len(chance) else 0)


def _minimise(f, low, high):
    """Smallest value of f on 120 points, refined by a golden-section search. Every point is a valid tuning value."""
    t = np.linspace(low, high, 120)
    y = [f(s) for s in t]
    i = int(np.argmin(y))
    a, b = t[max(i - 1, 0)], t[min(i + 1, 119)]
    for _ in range(80):
        c, d = a + 0.381966 * (b - a), a + 0.618034 * (b - a)
        a, b = (a, d) if f(c) <= f(d) else (c, b)
    middle = (a + b) / 2
    return min(((float(t[i]), y[i]), (float(middle), f(middle))), key=lambda pair: pair[1])


# ------------------------------------------------------------------------------------------------------ the lower bounds
def _binomial_test(G, delta, p0):
    """The most powerful test of level delta that certifies at small counts from Bin(G, p0): always up to `below`, with probability `extra` at the next."""
    k = binom.ppf(delta, G, p0).astype(int)
    below = np.where(binom.cdf(k, G, p0) <= delta, k, k - 1)
    size, following = np.where(below >= 0, binom.cdf(below, G, p0), 0.0), binom.pmf(below + 1, G, p0)
    return below, np.clip((delta - size) / np.where(following > 0, following, 1), 0, 1)


def _largest_mean(G, below, extra, p0):
    """The largest p1 < p0 at which that test has power 1/2, and whether it has this power at 0."""
    def power(p):
        return np.where(below >= 0, binom.cdf(below, G, p), 0.0) + extra * binom.pmf(below + 1, G, p)
    low, high = np.zeros_like(p0), p0.copy()
    enough = power(low) >= 0.5
    for _ in range(60):
        middle = (low + high) / 2
        ok = power(middle) >= 0.5
        low, high = np.where(ok, middle, low), np.where(ok, high, middle)
    return np.where(enough, high, 0.0), enough


def two_point_bound(alpha, rho, clusters, delta):
    """The largest margin that two laws on two common points exclude. Every upper mass p0 of the law with mean alpha gives a valid bound."""
    _check(alpha, rho, clusters, delta)

    def excluded(p0):
        p1 = _largest_mean(clusters, *_binomial_test(clusters, delta, p0), p0)[0]
        spread = np.minimum(np.sqrt(rho * alpha * (1 - alpha) / (p0 * (1 - p0))), np.minimum((1 - alpha) / (1 - p0), alpha / p0))

        def allowed(w):
            mean = alpha - (p0 - p1) * w
            return p1 * (1 - p1) * w**2 <= rho * mean * (1 - mean) * (1 + 1e-13)
        low, high = np.zeros_like(spread), spread.copy()
        for _ in range(60):
            middle = (low + high) / 2
            ok = allowed(middle)
            low, high = np.where(ok, middle, low), np.where(ok, high, middle)
        return (p0 - p1) * np.where(allowed(spread), spread, low)
    grid = np.unique(np.concatenate([np.exp(np.linspace(math.log(1e-4), math.log(0.97), 420)), np.linspace(0.02, 0.97, 200)]))
    coarse = excluded(grid)
    i = int(np.argmax(coarse))
    return float(max(coarse[i], excluded(np.linspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], 200)).max()))


def rare_cluster_bound(alpha, rho, clusters, delta):
    """The largest margin that two laws exclude which share one point, if the law with mean alpha has a rare bad cluster and the other a rare good one.

    A sample that shows only the common point is certified with probability at most p; every p from delta to 1/2 gives a valid bound."""
    _check(alpha, rho, clusters, delta)
    v = rho * alpha * (1 - alpha)

    def excluded(p):
        odds = np.expm1(np.log(p / delta) / clusters)                       # of the rare bad cluster
        t = np.minimum(np.sqrt(v * odds), (1 - alpha) * odds)
        common, q = alpha - t, -np.expm1(-np.log(2 * (1 - p)) / clusters)   # q: the share of the rare good cluster
        # the largest distance z <= common of the good cluster with q (1 - q) z^2 <= rho m (1 - m), where m = common - q z
        a, b, c = q * (1 - q) + rho * q * q, rho * q * (1 - 2 * common), -rho * common * (1 - common)
        z = np.where(a > 0, (-b + np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / np.where(a > 0, 2 * a, 1), common)
        return np.where(common >= 0, t + q * np.minimum(z, common), 0.0)
    grid = delta + (0.5 - delta) * np.linspace(0, 1, 4001)
    i = int(np.argmax(excluded(grid)))
    return float(excluded(np.linspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], 4001)).max())


# ------------------------------------------------------------------------------------------------------------ input checks
def _check(alpha, rho, clusters, delta):
    if not (0 < alpha <= 0.5 and 0 < rho <= 1 and clusters >= 1 and 0 < delta <= 0.1):
        raise ValueError("needs 0 < alpha <= 1/2, 0 < rho <= 1, at least one cluster and 0 < delta <= 1/10")


def _losses(losses):
    x = np.asarray(losses, dtype=float)
    if x.ndim != 1 or not len(x) or not ((x >= 0) & (x <= 1)).all():
        raise ValueError("needs one mean loss in [0, 1] for every cluster")
    return x
