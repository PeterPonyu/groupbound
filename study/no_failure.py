"""No failure at any site: limits of the beta-binomial model without a cap, by integration.   python study/no_failure.py OUT.json

Prior for the relative spread flat up to 3, prior for the mean on the whole range from 0 to 1: flat, Jeffreys for rates, or flat in the logarithm. Likelihood: largest mean whose profile
likelihood ratio stays below 1.645^2. Beside them the rule of three for all trials together and the site limit with a cap of 1.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import betaln
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import groupbound as S  # noqa: E402

M, K = np.exp(np.linspace(np.log(1e-9), np.log(1 - 1e-9), 6000)), 3 * (np.arange(900) + .5) / 900


def limits(sites, trials, delta=.05):
    a, k = M[:, None], K[None]
    s = (1 - a) / (a * k * k) - 1                                               # sum of the two parameters of the beta distribution; it does not exist for s <= 0
    log = np.where(s > 0, sites * (betaln(a * np.maximum(s, 1e-12), (1 - a) * np.maximum(s, 1e-12) + trials) - betaln(a * np.maximum(s, 1e-12), (1 - a) * np.maximum(s, 1e-12))), -np.inf)
    out = {}
    for name, power in dict(flat=1, jeffreys=.5, log=0).items():
        post = np.exp(log).sum(1) * np.gradient(np.log(M)) * M**power
        mass = np.cumsum(post) - post / 2
        out[name] = float(np.exp(np.interp(1 - delta, mass / post.sum(), np.log(M))))
    top = log.max(1)
    out['likelihood'] = float(M[np.flatnonzero(2 * (top.max() - top) <= norm.ppf(1 - delta)**2)[-1]])
    return dict(out, pooled=1 - delta**(1 / (sites * trials)), site=float(S.limit(0, trials, sites, 1.)))


if __name__ == '__main__':
    rows = [dict(sites=g, trials=m, **limits(g, m)) for g, m in ((12, 100), (12, 1000), (12, 10000), (30, 100), (60, 100))]
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1))
    for r in rows:
        print({k: float(f'{v:.4g}') for k, v in r.items()})
