#!/usr/bin/env python3
"""Upper bound on Delta*/sqrt(v x) from the tests on a grid of (G, delta).

Tests: (M), (C), (B), (S), the counting tests with exact binomial tails, and the randomised
test for fixed G. Every tuning value gives a valid bound, so a grid of tuning values is enough. Floating point, no enclosures.
Writes records/regime_map.json.   Usage: python -I -B checks/regime_map.py
"""
import json, math, os
import numpy as np
from scipy.stats import beta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LN2 = math.log(2)
U = np.exp(np.linspace(-4, 22, 1600))
H = (1 + U)*np.log1p(U) - U
C = np.exp(np.linspace(-3, 3.5, 900))


def ratio(G, L):
    A = L - LN2
    Gx = G*math.expm1(A/G)
    x = Gx/G
    c = {"M": math.sqrt(math.expm1(L)) + 1}
    s = L + LN2
    if s < G:
        c["C"] = 2*math.sqrt(s/(1 - s/G))
    b = 1 + U*np.sqrt(L/H)
    q = np.sqrt(H/L) - b/G
    ok = q > 0
    if ok.any():
        c["B"] = float(np.min(b[ok] + 1/(4*q[ok])))
    M = L + 2*C*C + 2.5*C
    q = 1 - 4*M/(3*G)
    ok = q > 0
    if ok.any():
        c["S"] = float(np.min(M[ok]/C[ok]/(1 + np.sqrt(q[ok]))))
    j = np.arange(0, G)
    d = math.exp(-L)
    p = beta.isf(d, j + 1, G - j)*(1 + 1e-13)
    r = beta.isf(.5, j + 1, G - j)*(1 - 1e-13)
    k = p < 1
    if k.any():
        c["count"] = math.sqrt(G)*float(np.min(np.sqrt(p[k]/(1 - p[k])) + np.sqrt((1 - r[k])/r[k])))
    u = x**(-1/3)
    if u <= 2**(1/G) - 1:
        c["random"] = math.sqrt(Gx)*(math.sqrt(1 + u + u**4) + u)
    t = min(c, key=c.get)
    return c[t]/math.sqrt(Gx), t


def main():
    Gs = sorted(set(int(round(g)) for g in np.exp(np.linspace(math.log(3), math.log(1000), 90))))
    Ls = np.exp(np.linspace(math.log(math.log(10)), math.log(30*math.log(10)), 72))
    R, T = [], []
    for L in Ls:
        row = [ratio(G, float(L)) for G in Gs]
        R.append([round(a, 5) for a, _ in row])
        T.append([b for _, b in row])
    R = np.array(R)
    i, k = np.unravel_index(int(np.argmax(R)), R.shape)
    out = {"G": Gs, "L": [float(l) for l in Ls], "ratio": R.tolist(), "test": T,
           "max": float(R.max()), "max_at": {"G": Gs[k], "delta": math.exp(-float(Ls[i]))}, "min": float(R.min())}
    # the largest value on the grid inside each region of the table of constants
    reg = {}
    for name, dmax, lam in (("0.1", .1, None), ("0.05", .05, None), ("0.01", .01, None), ("1e-4", 1e-4, None),
                            ("1e-4, 1/4", 1e-4, .25), ("1e-4, 1/10", 1e-4, .1)):
        m = np.array([[(l >= math.log(1/dmax) - 1e-9) and (lam is None or l/g <= lam) for g in Gs] for l in Ls])
        reg[name] = float(R[m].max())
    out["max_by_region"] = reg
    json.dump(out, open(os.path.join(ROOT, "records", "regime_map.json"), "w"))
    print(R.shape, out["max"], out["max_at"], out["min"], reg)


if __name__ == "__main__":
    main()
