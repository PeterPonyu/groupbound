#!/usr/bin/env python3
"""Checks the bound from a rare cluster on either side (practical_levels.py) over all samples and in exact arithmetic.

For an example with small denominators and for the best pairs at five designs, the most powerful level-delta test is built by the lemma of
Neyman and Pearson from every possible sample; its power at the alternative must not exceed 1/2.
Writes records/rare_on_both_sides.json.   Usage: python -I -B checks/rare_on_both_sides.py
"""
import itertools, json, math, os, sys
from fractions import Fraction as F
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import practical_levels as Q


def moments(law):
    m = sum(x*p for x, p in law.items())
    return m, sum(x*x*p for x, p in law.items()) - m*m


def largest_power(G, d, null, other):
    """largest power at `other` of a level-d test of `null` from G draws; laws as {loss: mass} in fractions"""
    points, cells = sorted(set(null) | set(other)), []
    for n in itertools.product(range(G + 1), repeat=len(points)):
        if sum(n) != G:
            continue
        c = math.factorial(G)
        for k in n:
            c //= math.factorial(k)
        p0 = p1 = F(c)
        for s, k in zip(points, n):
            p0 *= null.get(s, F(0))**k
            p1 *= other.get(s, F(0))**k
        if p0 or p1:
            cells.append((p0, p1))
    cells.sort(key=lambda z: (z[0] != 0, -(z[1]/z[0]) if z[0] else 0))
    left, power = d, F(0)
    for p0, p1 in cells:
        w = F(1) if p0 <= left else left/p0
        power += w*p1
        left -= w*p0
    return power


def main():
    out = {}
    # an example with small denominators
    a, rho, d, G = F(1, 4), F(1, 100), F(1, 10), 10
    null, other = {F(47, 200): F(25, 28), F(3, 8): F(3, 28)}, {F(47, 200): F(97, 100), F(0): F(3, 100)}
    (m0, v0), (m1, v1) = moments(null), moments(other)
    assert m0 == a and v0 <= rho*m0*(1 - m0) and v1 <= rho*m1*(1 - m1)
    power = largest_power(G, d, null, other)
    assert power < F(1, 2)
    two = Q.lower(G, float(d), [(float(a), float(rho))])[0]
    out["example"] = dict(alpha=.25, rho=.01, delta=.1, G=G, mean_of_the_alternative=float(m1), margin=float(a - m1), power=float(power),
                          two_point=two, best=Q.both_sides(G, float(d), float(a), float(rho))[0])
    # the best pairs at five designs, with masses and losses rounded to fractions inside the class
    small, tiny = 1 - 1e-6, F(1, 10**6)
    out["designs"] = []
    for al, rh, de, G in ((.25, .01, .1, 6), (.25, .05, .05, 6), (.5, .02, .1, 5), (.1, .05, .05, 7), (.25, .01, .01, 6)):
        margin, w = Q.both_sides(G, de, al, rh)
        A, R, frac = F(str(al)), F(str(rh)), lambda x: F(x).limit_denominator(10**9)
        t = w["t"]*small
        y = max(t*t/(rh*al*(1 - al)), t/(1 - al))
        h, c, q = frac(y/(1 + y)), frac(al - t), frac(w["q"]*small)
        null, other = {c: 1 - h, (A - c*(1 - h))/h: h}, {c: 1 - q, max(c - frac(w["z"]*small), F(0)): q}
        (m0, v0), (m1, v1) = moments(null), moments(other)
        assert m0 == A and v0 <= R*m0*(1 - m0)*(1 + tiny) and v1 <= R*m1*(1 - m1)*(1 + tiny) and min(other) >= 0 and max(null) <= 1
        power = largest_power(G, F(str(de)), null, other)
        assert abs(float(power) - .5) < 1e-5 and abs(float(A - m1)/margin - 1) < 1e-5
        out["designs"].append(dict(alpha=al, rho=rh, delta=de, G=G, margin=margin, margin_checked=float(A - m1), power=float(power)))
    json.dump(out, open(os.path.join(ROOT, "records", "rare_on_both_sides.json"), "w"), indent=0)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
