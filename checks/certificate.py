# Interval proof of the constants C for G >= 3.  Python 3 with mpmath.
from mpmath import iv
iv.dps = 30                           # 30 digits, always rounded outward
ln2 = iv.log(iv.mpf(2))

# C, delta_0, then for consecutive intervals of lambda, starting at 0,
# the right end point and a test: C, S with its c, or the u of (B).
# Last entry: what covers larger lambda.
ROWS = [
 ("3.2", "0.1", "0.2 C", "M 0.09"),
 ("3.2", "0.09", "0.227 C, 0.27 C", "M 0.08"),
 ("3.2", "0.08", "0.246 C, 0.366 3.7, 0.38 3.8", "M 0.07"),
 ("3.2", "0.07", "0.264 C, 0.444 4.2, 0.578 5.3, 0.679 6.2, 0.756 7, "
  "0.815 7.6, 0.86 8.1, 0.889 8.5, 0.901 8.6, 0.919 8.8, 0.946 9.1, "
  "0.987 9.6, 1.047 10, 1.135 11.4, 1.263 13, 1.444 16, 1.694 21, "
  "2.027 29, 2.455 45, 2.985 74", "count"),
 ("3.1", "0.05", "0.27 C, 0.462 4.3, 0.611 5.5, 0.728 6.6, 0.821 7.6, "
  "0.896 8.4, 0.956 9.2, 1.001 9.7, 1.018 9.9, 1.043 10, 1.079 10.7, "
  "1.13 11.3, 1.202 12.3, 1.303 14, 1.442 16, 1.631 19.6, 1.881 25, "
  "2.204 35, 2.609 52, 3.102 83, 3.3 100", "count"),
 ("2.8", "0.01", "0.268 C, 0.457 4.1, 0.619 5.4, 0.761 6.6, 0.886 7.9, "
  "0.997 9.2, 1.097 10.4, 1.187 11.7, 1.269 13, 1.343 14, 1.411 15.3, "
  "1.473 16.5, 1.53 17.6, 1.559 18, 1.592 19, 1.634 20, 1.687 21, "
  "1.754 22, 1.838 24, 1.943 27, 2.074 31, 2.235 36, 2.432 44, "
  "2.67 55, 2.954 72, 3.289 99, 3.678 143, 4.124 217, 4.3 260",
  "count"),
 ("2.5", "0.0001", "0.255 S1.5, 0.416 3.7, 0.567 4.7, 0.71 5.8, "
  "0.847 7, 0.98 8.4, 1.11 9.9, 1.237 11.6, 1.363 13.5, 1.488 15.6, "
  "1.613 18, 1.739 20.6, 1.866 23.7, 1.994 27, 2.124 31, 2.256 36, "
  "2.39 41, 2.527 47, 2.667 54, 2.811 62.6, 2.958 72, 3.097 83, "
  "3.208 92, 3.336 104, 3.483 120, 3.652 140, 3.845 167, 4.064 205, "
  "4.311 260, 4.587 335, 4.894 447, 5.232 614, 5.601 870, 6 1270, "
  "6.1 1400", "count"),
 ("2.4", "0.0001", "0.224 S1.6, 0.25 C", ""),
 ("2.1", "0.0001", "0.1 S1.9", "")]

def positive(z):
    assert z.a > 0
    return z

def margin(G, L, test):               # the number N of the four margins
    if test == "C":
        s = L + ln2
        return 2*iv.sqrt(s/positive(1 - s/G))
    if test[0] == "S":
        c = iv.mpf(test[1:])
        M = L + 2*c*c + 5*c/2
        return M/c/(1 + iv.sqrt(positive(1 - 4*M/(3*G))))
    u = iv.mpf(test)
    h = (1 + u)*iv.log(1 + u) - u
    b = 1 + u*iv.sqrt(L/h)
    return b + 1/(4*positive(iv.sqrt(h/L) - b/G))

def curve(L0, lam):                   # G(lambda), L(lambda)
    flat = L0 > 3*lam
    assert flat is not None           # None: the intervals overlap
    return (L0/lam, L0) if flat else (iv.mpf(3), 3*lam)

def root(L0, lam):                    # sqrt(Gx) on the curve
    if lam == 0:
        return iv.sqrt(L0 - ln2)
    G, L = curve(L0, lam)
    return iv.sqrt(G*(iv.exp((L - ln2)/G) - 1))

def count(lam):                       # f_2(lambda)
    y = iv.exp(lam - ln2/3) - 1
    return (iv.sqrt((4*iv.exp(lam) - 1)/y)
            + iv.sqrt((2*lam/ln2 + 3)/y))

def mean(d1, d2, lam):                # (M) for d2 <= delta <= d1
    A = iv.log(1/d1) - ln2
    t = lam*A/iv.log(1/d1)
    return (iv.sqrt(1/d2 - 1) + 1)/iv.sqrt(A*(iv.exp(t) - 1)/t)

def bounds(delta, cells, rest):
    d, left, out = iv.mpf(delta), iv.mpf(0), []
    L0 = iv.log(1/d)
    for cell in cells.split(","):
        end, test = cell.split()
        right = iv.mpf(end)
        out.append(margin(*curve(L0, right), test)/root(L0, left))
        left = right
    if rest == "count":
        out.append(count(left))
    elif rest:
        out.append(mean(d, iv.mpf(rest[1:]), left))
    return out

if __name__ == "__main__":
    for C, delta, cells, rest in ROWS:
        top = max(z.b for z in bounds(delta, cells, rest))
        assert top < iv.mpf(C).a
        print("C =", C, " delta <=", delta, " bound", round(float(top), 6))
