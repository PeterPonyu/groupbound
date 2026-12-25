#!/usr/bin/env python3
"""Runs checks/certificate.py, and writes records/certificate.json: the bound for each row of the table of
constants, enclosures of the constants of the factor four, and point checks of the reduction to a curve at random (G, L).
Usage: python -I -B checks/run_certificate.py"""
import importlib.util, json, math, os, random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROG = os.path.join(HERE, "certificate.py")
spec = importlib.util.spec_from_file_location("certificate", PROG)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
iv, ln2 = P.iv, P.ln2
NAMES = ["delta<=0.1", "delta<=0.05", "delta<=0.01", "delta<=0.0001", "delta<=0.0001,lambda<=1/4", "delta<=0.0001,lambda<=1/10"]


def up(x):
    return math.nextafter(float(x), math.inf)


def parse(cells):
    return [tuple(c.split()) for c in cells.split(",")]


def f1(lam, L, z):
    lam, L, z = iv.mpf(lam), iv.mpf(L), iv.mpf(z)
    return ((iv.sqrt(2) + 1/iv.sqrt(L))/(1 - lam/3) + 1/iv.sqrt(3 - lam))*iv.sqrt(lam/z)*iv.exp(-z/4)


def f3(d):
    L = iv.log(1/iv.mpf(d))
    A, B = L - ln2, L - 2*ln2
    return iv.sqrt(2*L/B) + L/(3*iv.sqrt(A*B)) + 1/iv.sqrt(B)


def number(G, L, test, stretch):
    """N in double precision; stretch is the factor sqrt(m) of the tuning value of (S)"""
    if test == "C":
        s = L + math.log(2)
        return 2*math.sqrt(s/(1 - s/G))
    if test[0] == "S":
        c = float(test[1:])*stretch
        M = L + 2*c*c + 2.5*c
        return M/c/(1 + math.sqrt(1 - 4*M/(3*G)))
    u = float(test)
    h = (1 + u)*math.log1p(u) - u
    b = 1 + u*math.sqrt(L/h)
    return b + 1/(4*(math.sqrt(h/L) - b/G))


def main():
    out = {"arithmetic": "mpmath.iv, 30 decimal digits, outward rounding", "lists": [], "rows": {}}
    for C, delta, cells, rest in P.ROWS:
        b = P.bounds(delta, cells, rest)
        assert all(z.b < iv.mpf(C).a for z in b)
        out["lists"].append(dict(constant=C, delta=delta, intervals=len(parse(cells)), rest=rest, largest=up(max(z.b for z in b)),
                                 beyond_the_list=up(b[-1].b) if rest else None))
    # the first four lists together prove the row for delta <= 0.1; every other list is one row
    for name, part in zip(NAMES, [out["lists"][:4]] + [[q] for q in out["lists"][4:]]):
        out["rows"][name] = dict(constant=part[0]["constant"], bound=max(q["largest"] for q in part), intervals=sum(q["intervals"] for q in part),
                                 further=sum(bool(q["rest"]) for q in part))
    out["intervals"] = sum(q["intervals"] for q in out["lists"])
    out["further"] = sum(bool(q["rest"]) for q in out["lists"])

    ln10, ln5 = iv.log(iv.mpf(10)), iv.log(iv.mpf(5))
    lam0 = ln10/3
    out["factor_four"] = {"f1(0+)": up((iv.sqrt(ln10/ln5)*(iv.sqrt(2) + 1/iv.sqrt(ln10) + 1/iv.sqrt(3))).b),
                       "f1(ln10/3)": up(f1(lam0, ln10, ln5/3).b), "f1(7/4)": up(f1("1.75", "5.25", iv.mpf("1.75") - ln2/3).b),
                       "f2(7/4)": up(P.count(iv.mpf("1.75")).b), "f3(ln10)": up(f3("0.1").b)}
    assert all(v < 4 for v in out["factor_four"].values())
    out["linear_branch"] = {d: up(f3(d).b) for d in ("0.1", "0.05", "0.01", "0.0001")}
    out["linear_branch"]["limit"] = up((iv.sqrt(2) + iv.mpf(1)/3).b)

    # random integers G and random L: the tuning of the list, carried along the ray, never exceeds the constant
    rng, n, worst = random.Random(20261221), 0, {}
    for C, delta, cells, rest in P.ROWS:
        L0, lst, w = math.log(1/float(delta)), parse(cells), 0.
        end = float(lst[-1][0])
        for _ in range(20000):
            G = int(3*math.exp(rng.random()*9)) if rng.random() < .8 else rng.randint(3, 12)
            lam = rng.random()*end if rng.random() < .5 else end*10**(-3*rng.random())
            L = max(L0, lam*G)*(1 + rng.random()*(rng.random() < .5))
            if L/G > end:
                continue
            test = next(t for e, t in lst if L/G <= float(e))
            q = number(G, L, test, math.sqrt(L/max(L0, 3*L/G)))/math.sqrt(G*math.expm1((L - math.log(2))/G))
            assert q <= float(C), (C, delta, G, L, test, q)
            w, n = max(w, q), n + 1
        worst[C + ", " + delta] = w
    out["point_checks"] = {"n": n, "largest_ratio": worst}
    json.dump(out, open(os.path.join(ROOT, "records", "certificate.json"), "w"), indent=1)
    for k, v in out["rows"].items():
        print(k, v)
    print(out["intervals"], "intervals,", out["further"], "further bounds;", out["factor_four"], out["linear_branch"], out["point_checks"])


if __name__ == "__main__":
    main()
