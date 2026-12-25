#!/usr/bin/env python3
"""One cluster: the smallest certifiable margin of the definition itself, as a linear program over all tests and all laws on a grid of [0,1]
(many null means above alpha and many alternative means, no reduction, no monotone test assumed). It must lie between D and the proved
bound for G = 1, and an infeasible design must have power below 1/2 even at the mean 0. Writes records/one_cluster_lp.json."""
import json, math, os, sys
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def power(a, rho, delta, D, n=121):
    r, v = max(a - D, 0.), rho*a*(1 - a)
    x = 1/(2*delta) - 1
    X = np.array(sorted({*np.linspace(0, 1, n).tolist(), *(y for y in (a, r, a + v/a, a + v/max(D, 1e-9), a - math.sqrt(v*x)) if 0 <= y <= 1)}))
    nulls = np.unique(np.concatenate([[a], a + (1 - a)*np.linspace(0, .98, 12)**2]))
    alts = np.unique(np.concatenate([[r], np.linspace(0, r, 8)]))
    N, nv = len(X), len(X) + 3*(len(nulls) + len(alts)) + 1
    I, J, V, b = [], [], [], []

    def row(cols, vals, rhs):
        I.extend([len(b)]*len(cols)); J.extend(cols); V.extend(vals); b.append(rhs)
    # duality: sup E phi over laws with mean m and variance <= cap is the least a0 + a1 m + a2 (cap + m^2) with a0 + a1 y + a2 y^2 >= phi(y), a2 >= 0
    for k, m in enumerate([*nulls, *alts]):
        o, null, s = N + 3*k, k < len(nulls), rho*m*(1 - m) + m*m
        for i, y in enumerate(X):
            row([i, o, o + 1, o + 2], [1, -1, -y, -y*y] if null else [-1, 1, y, -y*y], 0)
        row([o, o + 1, o + 2] + ([] if null else [nv - 1]), [1, m, s] if null else [-1, -m, s, 1], delta if null else 0)
    s = linprog(-np.eye(1, nv, nv - 1)[0], A_ub=coo_matrix((V, (I, J)), shape=(len(b), nv)).tocsr(), b_ub=b, method="highs",
                bounds=[(0, 1)]*N + [(None, None), (None, None), (0, None)]*(len(nulls) + len(alts)) + [(None, None)])
    assert s.status == 0
    return s.x[-1]


out = []
for a, rho, delta in ((.25, .02, .1), (.5, .05, .1), (.5, .2, .1), (.1, .005, .05), (.4, .01, .01), (.25, .3, .1)):
    v, x = rho*a*(1 - a), 1/(2*delta) - 1
    if v*x > a*a:
        p = power(a, rho, delta, a)
        out.append(dict(alpha=a, rho=rho, delta=delta, feasible=False, power_at_mean_0=p, ok=bool(p < .5)))
    else:
        D = math.sqrt(v*x)
        assert D <= (1 - a)*x
        lo, hi = .5*D, a
        assert power(a, rho, delta, a) >= .5 - 1e-9
        for _ in range(13):
            m = (lo + hi)/2
            lo, hi = (lo, m) if power(a, rho, delta, m) >= .5 - 1e-9 else (m, hi)
        proved = min(math.sqrt(2 + 1/x) + 1/math.sqrt(x), a/D)
        # on a grid the null has fewer laws, so the program may fall slightly below D
        out.append(dict(alpha=a, rho=rho, delta=delta, feasible=True, D=D, margin=hi, margin_over_D=hi/D, proved_bound=proved, ok=bool(.995 <= hi/D <= proved + 1e-3)))
    print(out[-1])
json.dump(out, open(os.path.join(ROOT, "records", "one_cluster_lp.json"), "w"), indent=1)
print("PASS" if all(o["ok"] for o in out) else "FAIL")
sys.exit(not all(o["ok"] for o in out))
