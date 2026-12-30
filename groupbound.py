"""An upper limit for the mean failure probability of a fleet whose sites differ, from trials at a few of them.

A site (a plant, a machine, a vehicle) fails a trial with its own probability p. Over the fleet p has the mean mu, and its standard deviation is at most k * mu; k is the cap for
the relative spread. G sites are drawn at random, m trials are made at each, F trials fail in all. If mu is alpha, few failures are most probable in the fleet in which a share
k^2/(1+k^2) of the sites never fails and every other site has the failure probability alpha (1+k^2). For every integer t > F

    P(F <= c)  <=  E[ C(t-F+1, 2) ] / C(t-c+1, 2)          (C(j, 2) = 0 for j < 2; expectation in that fleet)

and the limit is the smallest alpha for which the right side, at its best t, is at most delta. After no failure it is exact, and no smaller limit is possible.

    limit(failures, trials, sites, k)            failures in all, the same number of trials at every site
    limit_uneven(failures, trials_of_sites, k)   different numbers of trials
    zero(trials, sites, k)                       closed form for no failure; times all trials it is the constant R of the rule of three
    factor(sites, k)                             measured losses between 0 and 1: limit = factor * average loss
    plan(k, ratio)                               number of sites that shows a level of ratio * mean in at least half of all demonstrations
    fewest_sites(k)                              with fewer sites there is no limit at all
    raised(losses, k)                            the cap, or the spread of the losses in the sample if that is larger

The error probability delta is 0.05 unless another one is given.
"""
import math
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import bdtr, gammaln

DELTA = 0.05


def _binomial(n, q):
    """probabilities of 0 ... n"""
    j = np.arange(n + 1)
    if q >= 1:
        return (j == n).astype(float)
    return np.exp(gammaln(n + 1) - gammaln(j + 1) - gammaln(n - j + 1) + j * math.log(q) + (n - j) * math.log1p(-q))


def _q(alpha, k):
    """share of the failing sites; losses of at most 1 leave no more spread than (1 - alpha)/alpha"""
    return 1 / (1 + min(k * k, (1 - alpha) / alpha))


def _moment(t, size, p):
    """E[C(t-F+1, 2)] for F ~ binomial(size, p), arrays of sizes"""
    size = np.asarray(size, float)

    def cdf(j, n):
        return np.where(j < 0, 0.0, np.where(n <= np.maximum(j, 0), 1.0, bdtr(np.maximum(j, 0), np.maximum(n, 1).astype(np.int64), p)))
    return np.maximum((t * t + t) * cdf(t, size) - 2 * t * size * p * cdf(t - 1, size - 1) + size * (size - 1) * p * p * cdf(t - 2, size - 2), 0) / 2


def bound(c, alpha, trials, sites, k, start=None):
    """the right side at its best t, and this t: a bound on P(F <= c) if the mean failure probability is alpha"""
    q = _q(alpha, k)
    weight, p = _binomial(sites, q), min(alpha / q, 1.0)
    keep = weight > 1e-17
    size, weight = np.arange(sites + 1)[keep] * float(trials), weight[keep]
    seen = {}

    def value(t):
        if t not in seen:
            seen[t] = float(weight @ _moment(t, size, p)) / ((t - c + 1) * (t - c) / 2)
        return seen[t]
    t = max(start or c + 1, c + 1)
    step = max(1, (t - c) // 8)
    while True:                                                                 # the ratio falls to one minimum and rises again
        if value(t + step) < value(t):
            t += step
            step *= 2
        elif t - step > c and value(t - step) < value(t):
            t -= step
            step *= 2
        elif step == 1:
            return min(value(t), 1.0), t
        else:
            step = max(1, step // 4)


def limit(c, trials, sites, k, delta=DELTA, near=None):
    """smallest mean failure probability that c failures in sites * trials trials refute; near: a value in the neighbourhood, to save time"""
    memory = [None]

    def f(a):
        v, memory[0] = bound(c, math.exp(a), trials, sites, k, memory[0])
        return math.log(max(v, 1e-300) / delta)
    if c >= sites * trials or f(math.log1p(-1e-12)) > 0:
        return 1.0
    memory[0] = None
    low, high = math.log(max(c / (sites * trials), 1e-15)), math.log1p(-1e-12)
    if near:
        a, b = max(low, math.log(near) - .25), min(high, math.log(near) + .25)
        if f(a) > 0 >= f(b):
            low, high = a, b
    if f(low) <= 0:
        return math.exp(low)
    return math.exp(brentq(f, low, high, xtol=1e-7, rtol=1e-12))


def limit_uneven(c, trials, k, delta=DELTA):
    """the same for sites with different numbers of trials; trials: one number per site"""
    trials = np.asarray(trials, int)

    def value(alpha):
        q = _q(alpha, k)
        p, best, top = min(alpha / q, 1.0), 1.0, int(c + 1)
        reach = min(int(2 * c + 40), int(trials.sum()) + 1)
        law = np.zeros(reach + 1)
        law[0] = 1
        for m in trials:
            one = q * _binomial(int(m), p)[:reach + 1]
            one[0] += 1 - q
            law = np.convolve(law, one)[:reach + 1]
        j = np.arange(reach + 1)
        for t in range(top, reach + 1):
            best = min(best, float(law @ (np.maximum(t - j + 1, 0) * np.maximum(t - j, 0) / 2)) / ((t - c + 1) * (t - c) / 2))
        return best
    low, high = max(c / trials.sum(), 1e-15), 1.0
    if value(1 - 1e-12) > delta:
        return 1.0
    for _ in range(45):
        a = math.sqrt(low * high)
        low, high = (low, a) if value(a) <= delta else (a, high)
    return high


def zero(trials, sites, k, delta=DELTA):
    """no failure in all: the mean failure probability is below this; infinite if the sites are too few (failure probabilities far below 1)"""
    s = 1 + k * k
    room = 1 - s * (1 - delta**(1 / sites))
    return (1 - room**(1 / trials)) / s if room > 0 else math.inf


@lru_cache(None)
def shrink(sites, k, delta=DELTA):
    """largest g with P(average loss <= g * mean) <= delta by the same argument with (t - S)^2, S the sum of the losses"""
    if k == 0:
        return 1.0
    q = 1 / (1 + k * k)
    many, w = np.arange(sites + 1), _binomial(sites, q)
    if w[0] > delta:
        return 0.0
    steps = np.exp(np.linspace(math.log(1e-3), math.log(sites + 1), 60))

    def value(c):
        """the right side at the best t for the sum c (in units of mean/q)"""
        t = c + steps
        v = (np.maximum(t[:, None] - many, 0)**2 @ w) / steps**2
        i = int(v.argmin())
        a, b = steps[max(i - 1, 0)], steps[min(i + 1, len(steps) - 1)]
        fine = np.linspace(a, b, 200)
        return min(v[i], float(((np.maximum(c + fine[:, None] - many, 0)**2 @ w) / fine**2).min()))
    top = sites * q
    return brentq(lambda c: math.log(max(value(c), 1e-300) / delta), 0, top * (1 - 1e-9), xtol=1e-9) / top if value(0) < delta else 0.0


def factor(sites, k, delta=DELTA):
    g = shrink(sites, k, delta)
    return 1 / g if g > 0 else math.inf


def fewest_sites(k, delta=DELTA):
    """smallest number of sites that gives any limit: with fewer, all of them may be free of failures by chance"""
    return math.floor(math.log(1 / delta) / math.log(1 + 1 / (k * k))) + 1 if k > 0 else 1


def plan(k, ratio, delta=DELTA, most=5000):
    """smallest number of sites for which factor * (1 + k/sqrt(sites)) is at most ratio"""
    for sites in range(1, most):
        if shrink(sites, k, delta) > 0 and factor(sites, k, delta) * (1 + k / math.sqrt(sites)) <= ratio:
            return sites
    return None


def raised(losses, k):
    """the cap k, or the relative spread of the losses at the sites of the sample if that is larger; a raised cap can only make the limit larger"""
    x = np.asarray(losses, float)
    return max(k, float(x.std(ddof=1) / x.mean())) if x.sum() > 0 else k
