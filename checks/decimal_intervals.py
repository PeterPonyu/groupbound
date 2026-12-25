"""A second interval arithmetic, independent of mpmath: python decimal (libmpdec), 40 digits, outward rounding.
+ - * / use directed rounding; exp, ln, sqrt are correctly rounded to nearest in libmpdec and are then widened by one unit."""
from decimal import Decimal as Dc, Context, ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_EVEN
P = 40
lo = Context(prec=P, rounding=ROUND_FLOOR, Emin=-10**6, Emax=10**6)
hi = Context(prec=P, rounding=ROUND_CEILING, Emin=-10**6, Emax=10**6)
ne = Context(prec=P, rounding=ROUND_HALF_EVEN, Emin=-10**6, Emax=10**6)


class I:
    __slots__ = ("a", "b")

    def __init__(s, a, b=None):
        a = Dc(a) if not isinstance(a, Dc) else a
        b = a if b is None else (Dc(b) if not isinstance(b, Dc) else b)
        assert a <= b
        s.a, s.b = a, b

    @staticmethod
    def of(x):
        return x if isinstance(x, I) else I(str(x))

    def __add__(s, o):
        o = I.of(o)
        return I(lo.add(s.a, o.a), hi.add(s.b, o.b))
    __radd__ = __add__

    def __neg__(s):
        return I(-s.b, -s.a)

    def __sub__(s, o):
        return s + (-I.of(o))

    def __rsub__(s, o):
        return I.of(o) - s

    def __mul__(s, o):
        o = I.of(o)
        p = [(x, y) for x in (s.a, s.b) for y in (o.a, o.b)]
        return I(min(lo.multiply(*q) for q in p), max(hi.multiply(*q) for q in p))
    __rmul__ = __mul__

    def inv(s):
        assert s.a > 0 or s.b < 0
        return I(lo.divide(Dc(1), s.b), hi.divide(Dc(1), s.a))

    def __truediv__(s, o):
        o = I.of(o)
        assert o.a > 0 or o.b < 0
        p = [(x, y) for x in (s.a, s.b) for y in (o.a, o.b)]
        return I(min(lo.divide(*q) for q in p), max(hi.divide(*q) for q in p))

    def __rtruediv__(s, o):
        return I.of(o)/s

    def __lt__(s, o):
        o = I.of(o)
        if s.b < o.a:
            return True
        if s.a >= o.b:
            return False
        raise ValueError("undecided")

    def __repr__(s):
        return f"[{s.a}, {s.b}]"


def mono(f, x):
    return I(lo.next_minus(f(x.a)), hi.next_plus(f(x.b)))


def exp(x):
    return mono(ne.exp, I.of(x))


def ln(x):
    return mono(ne.ln, I.of(x))


def sqrt(x):
    x = I.of(x)
    assert x.a >= 0
    return mono(ne.sqrt, x)


if __name__ == "__main__":
    print(ln(2), exp(1), sqrt(2))
