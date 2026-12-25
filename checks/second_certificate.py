#!/usr/bin/env python3
"""The certificate a second time, written independently of certificate.py: another interval arithmetic
(decimal_intervals.py, 40 decimal digits), and only the lists are read, as text, from the first program.
Also evaluates the constants of the factor four and compares everything with records/certificate.json. Writes records/second_certificate.json.
Usage: python -B checks/second_certificate.py"""
import ast, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from decimal_intervals import I, Dc, exp, ln, sqrt

text = open(os.path.join(HERE, "certificate.py")).read()
rows = ast.literal_eval(re.search(r"^ROWS = (\[.*?\])\n\n", text, re.S | re.M).group(1))
ln2, zero = ln(2), I.of(0)


def N(G, L, test):
    if test == "C":                                   # (C): N = 2 sqrt(s/(1-s/G)), s = L + ln 2 < G
        s = L + ln2
        assert zero < 1 - s/G
        return 2*sqrt(s/(1 - s/G))
    if test.startswith("S"):                          # (S): M = L + 2c^2 + 5c/2, 4M < 3G
        c = I.of(test[1:])
        M = L + 2*c*c + I.of("2.5")*c
        q = 1 - 4*M/(3*G)
        assert zero < q
        return (M/c)/(1 + sqrt(q))
    u = I.of(test)                                    # (B)
    h = (1 + u)*ln(1 + u) - u
    b = 1 + u*sqrt(L/h)
    q = sqrt(h/L) - b/G
    assert zero < q
    return b + 1/(4*q)


def Gx(L0, lam):                                      # G x = G(e^((L-ln 2)/G) - 1) at lam on the curve; limit L0 - ln 2 at 0
    if I.of(lam).b == 0:
        return L0 - ln2
    L = L0 if 3*I.of(lam) < L0 else 3*I.of(lam)
    G = L/I.of(lam)
    return G*(exp((L - ln2)/G) - 1)


def f2(lam):
    e = exp(I.of(lam))
    c = exp(-ln2/3)*e - 1
    return sqrt((4*e - 1)/c) + sqrt((2*I.of(lam)/ln2 + 3)/c)


def plain_mean(d1, d2, lam):
    A, L = ln(1/(2*I.of(d1))), ln(1/I.of(d1))
    t = I.of(lam)*A/L
    return (sqrt(1/I.of(d2) - 1) + 1)/sqrt(A*(exp(t) - 1)/t)


out, first = {"arithmetic": "decimal, 40 digits, directed rounding", "lists": []}, json.load(open(os.path.join(ROOT, "records", "certificate.json")))
for (C, delta, cells, rest), other in zip(rows, first["lists"], strict=True):
    L0, left, worst, n = ln(1/I.of(delta)), "0", Dc(0), 0
    for cell in cells.split(","):
        right, test = cell.split()
        assert Dc(left) < Dc(right)
        lam = I.of(right)
        L = L0 if 3*lam < L0 else 3*lam
        worst = max(worst, (N(L/lam, L, test)/sqrt(Gx(L0, left))).b)
        left, n = right, n + 1
    if rest == "count":
        worst = max(worst, f2(left).b)
    elif rest:
        worst = max(worst, plain_mean(delta, rest.split()[1], left).b)
    assert worst < Dc(C)
    out["lists"].append(dict(constant=C, delta=delta, intervals=n, largest=float(worst)))
    assert n == other["intervals"] and abs(float(worst) - other["largest"]) < 1e-12, (C, delta, worst, other)
l10 = ln(10)
f1 = lambda lam, L, z: ((sqrt(2) + 1/sqrt(L))/(1 - lam/3) + 1/sqrt(3 - lam))*sqrt(lam/z)*exp(-z/4)
f3 = lambda L: sqrt(2*L/(L - 2*ln2)) + L/(3*sqrt((L - ln2)*(L - 2*ln2))) + 1/sqrt(L - 2*ln2)
out["factor_four"] = {"f1(0+)": float((sqrt(l10/ln(5))*(sqrt(2) + 1/sqrt(l10) + 1/sqrt(3))).b), "f1(ln10/3)": float(f1(l10/3, l10, ln(5)/3).b),
                   "f1(7/4)": float(f1(I.of("1.75"), I.of("5.25"), I.of("1.75") - ln2/3).b), "f2(7/4)": float(f2("1.75").b), "f3(ln10)": float(f3(l10).b)}
gap = max([abs(a["largest"] - b["largest"]) for a, b in zip(out["lists"], first["lists"])] + [abs(v - first["factor_four"][k]) for k, v in out["factor_four"].items()])
out["intervals"], out["largest_difference_from_first_program"] = sum(q["intervals"] for q in out["lists"]), gap
assert gap < 1e-12
json.dump(out, open(os.path.join(ROOT, "records", "second_certificate.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
