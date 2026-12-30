"""Upper limits, with confidence 1 - DELTA, for the mean loss of a fleet from the losses of a few of its sites: those in common use, and three that hold without a cap.

x: losses per site (samples x sites), f: failed trials, n: trials. Every function returns one limit per sample.
"""
import math

import numpy as np
from scipy.special import betaln, gammaln
from scipy.stats import beta, norm, t as student

DELTA = 0.05


# ------------------------------------------------------------------------------------------------------------- usual limits
def t_limit(x, delta=DELTA):
    g = x.shape[1]
    return np.minimum(x.mean(1) + student.ppf(1 - delta, g - 1) * x.std(1, ddof=1) / math.sqrt(g), 1.0)


def pooled(f, n, delta=DELTA):
    """Clopper-Pearson for all trials together"""
    f, n = f.sum(1), n.sum(1)
    return np.where(f >= n, 1.0, beta.ppf(1 - delta, f + 1, np.maximum(n - f, 1e-9)))


def design_effect(x, n, delta=DELTA):
    """Korn and Graubard: Clopper-Pearson with the effective number of trials; all trials if no site has a failure"""
    g, m, total = x.shape[1], x.mean(1), n.sum(1)
    var = x.var(1, ddof=1) / g
    with np.errstate(divide="ignore", invalid="ignore"):
        size = m * (1 - m) / var * (student.ppf(1 - delta, total - 1) / student.ppf(1 - delta, g - 1))**2
    size = np.where((m <= 0) | (var <= 0), total, np.minimum(size, total))
    hit = size * m
    return np.where(hit >= size, 1.0, beta.ppf(1 - delta, hit + 1, np.maximum(size - hit, 1e-9)))


def bootstrap(x, rng, resamples=2000, block=250, delta=DELTA):
    """percentile limit and the bias-corrected accelerated one, sites resampled"""
    g, plain, bca = x.shape[1], [], []
    for s in range(0, len(x), block):
        y = x[s:s + block]
        w = rng.multinomial(g, np.full(g, 1 / g), resamples) / g
        means, m = np.sort(y @ w.T, axis=1), y.mean(1)
        plain.append(means[:, min(int(math.ceil((1 - delta) * resamples)) - 1, resamples - 1)])
        below = ((means < m[:, None] - 1e-15).sum(1) + 0.5 * (np.abs(means - m[:, None]) <= 1e-15).sum(1)) / resamples
        z0 = norm.ppf(np.clip(below, 1 / resamples, 1 - 1 / resamples))
        c = y - m[:, None]
        s2 = (c**2).sum(1)
        a = np.where(s2 > 0, (c**3).sum(1) / (6 * np.maximum(s2, 1e-300)**1.5), 0)
        z = z0 + norm.ppf(1 - delta)
        p = norm.cdf(z0 + z / np.maximum(1 - a * z, 1e-9))
        i = np.clip(np.ceil(p * resamples).astype(int) - 1, 0, resamples - 1)
        bca.append(means[np.arange(len(y)), i])
    return np.minimum(np.concatenate(plain), 1), np.minimum(np.concatenate(bca), 1)


class BetaBinomial:
    """Limits from the beta-binomial model: likelihood ratio, and Bayes with a prior that is flat in the logarithm of the mean and in the relative spread up to 3.

    The log-likelihood of every site of the population is tabulated once on a grid of means and spreads; `mean` is one of the grid points."""

    def __init__(self, f, n, mean, fine=1):
        f, n = np.round(f).astype(float), np.round(n).astype(float)
        self.kind, back = np.unique(np.stack([f, n], 1), axis=0, return_inverse=True)
        self.back = back.ravel()
        low, high = mean / 300, min(0.97, max(0.6, mean * 1.2)) if mean > 1e-3 else 300 * mean
        steps = [(low, mean / 2.5, 14), (mean / 2.5, mean, 46), (mean, min(2.5 * mean, high), 46), (min(2.5 * mean, high), high, 30)]          # close steps, 2%, around the mean
        self.mu = np.unique(np.concatenate([np.exp(np.linspace(math.log(a), math.log(b), int(q * fine) + 1)) for a, b, q in steps if b > a * 1.0001]))
        width = np.r_[np.linspace(.03, .27, int(5 * fine), endpoint=False), np.exp(np.linspace(math.log(.27), math.log(3), int(44 * fine), endpoint=False)), np.exp(np.linspace(math.log(3), math.log(30), int(12 * fine)))]
        spreads = len(width)
        m, k = self.mu[:, None], width[None]                                                         # relative spread of the failure probabilities
        s = (1 - m) / (m * k * k) - 1                                                                # a + b of the beta distribution
        fair = s > 1e-3
        s = np.maximum(s, 1e-3)
        table = np.empty((len(self.kind), len(self.mu), spreads), np.float32)
        for i, (u, v) in enumerate(self.kind):
            table[i] = np.where(fair, betaln(u + m * s, v - u + (1 - m) * s) - betaln(m * s, (1 - m) * s) + gammaln(v + 1) - gammaln(u + 1) - gammaln(v - u + 1), -1e4)
        self.table = table.reshape(len(self.kind), -1)
        prior = np.gradient(np.log(self.mu))[:, None] * np.gradient(k[0])[None] * (k <= 3)           # flat in the logarithm of the mean and in the spread up to 3
        self.prior = np.where(fair & (prior > 0), np.log(np.maximum(prior, 1e-300)), -1e4).astype(np.float32)

    def limits(self, pick, delta=DELTA, block=200):
        ratio, bayes, cut = [], [], norm.ppf(1 - delta)**2
        kinds = self.back[pick]
        for s in range(0, len(pick), block):
            here = kinds[s:s + block]
            often = np.zeros((len(here), len(self.kind)), np.float32)                                # how often each kind of site was drawn
            np.add.at(often, (np.arange(len(here))[:, None], here), 1)
            log = often @ self.table
            log = log.reshape(len(log), len(self.mu), -1).astype(np.float64)
            best = log.max(2)
            top, where = best.max(1), best.argmax(1)
            far = 2 * (top[:, None] - best) - cut                                                    # negative inside the interval
            inside = np.where(far <= 0, np.arange(len(self.mu)), -1).max(1)                          # last grid mean inside
            nxt = np.minimum(inside + 1, len(self.mu) - 1)
            r = np.arange(len(log))
            share = np.clip(-far[r, inside] / np.maximum(far[r, nxt] - far[r, inside], 1e-12), 0, 1)
            ratio.append(np.exp((1 - share) * np.log(self.mu[inside]) + share * np.log(self.mu[nxt])))
            post = log + self.prior - top[:, None, None]
            post = np.exp(post).sum(2)
            total = np.cumsum(post, 1) - post / 2                                                    # the mass of a grid mean lies around it, half of it below
            total /= post.sum(1)[:, None]
            i = np.minimum((total < 1 - delta).sum(1), len(self.mu) - 1)
            lo = np.where(i > 0, total[r, np.maximum(i - 1, 0)], 0)
            w = (1 - delta - lo) / np.maximum(total[r, i] - lo, 1e-300)
            left = np.where(i > 0, np.log(self.mu[np.maximum(i - 1, 0)]), np.log(self.mu[0]) - 1)
            bayes.append(np.exp(left + w * (np.log(self.mu[i]) - left)))
        return np.minimum(np.concatenate(ratio), 1), np.minimum(np.concatenate(bayes), 1)


# --------------------------------------------------------------------------------------------- limits that need no cap at all
def hoeffding(x, delta=DELTA):
    return np.minimum(x.mean(1) + math.sqrt(math.log(1 / delta) / (2 * x.shape[1])), 1.0)


def empirical_bernstein(x, delta=DELTA):
    g, L = x.shape[1], math.log(2 / delta)
    return np.minimum(x.mean(1) + np.sqrt(2 * x.var(1, ddof=1) * L / g) + 7 * L / (3 * (g - 1)), 1.0)


def betting(x, grid, delta=DELTA):
    """capital that bets on losses below the claimed mean, with bets from the losses seen before; every mean above the limit is refuted"""
    cap = np.zeros((len(x), len(grid)))
    top = np.zeros_like(cap)
    s, s2 = np.full(len(x), 0.5), np.full(len(x), 0.25)
    for i in range(x.shape[1]):
        m, v = s / (i + 1), s2 / (i + 1)
        lead = grid[None] - m[:, None]
        bet = np.clip(lead / (v[:, None] + lead**2), 0, 0.75 / (1 - grid[None]))
        cap += np.log1p(bet * (grid[None] - x[:, i:i + 1]))
        top = np.maximum(top, cap)
        s += x[:, i]
        s2 += (x[:, i] - s / (i + 2))**2
    refuted = top >= math.log(1 / delta)
    last = np.where(~refuted, np.arange(len(grid)), -1).max(1)                                        # the largest mean that is not refuted
    return np.where(last + 1 < len(grid), grid[np.minimum(last + 1, len(grid) - 1)], 1.0)
