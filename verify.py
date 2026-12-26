"""Finite exact checks for integral linear matroid parity in deterministic quasi-NC.

Only the Python standard library is required. With p=0 the scalar field is
Q, and the polynomial coefficients in the tests are integers. Kronecker
indices are injective up to the degrees used in the tests. Equation and
section numbers refer to the accompanying paper.
Run with OMP_NUM_THREADS=1 python3 -I -B -W error verify.py.
"""

import os
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from random import Random

if not __debug__ or os.environ.get("OMP_NUM_THREADS") != "1":
    raise RuntimeError("Use OMP_NUM_THREADS=1 and leave assertions enabled")

def mod(x, p):
    return x % p if p else x


def inv(x, p):
    return pow(x, -1, p) if p else Fraction(1, x)


def unit(n, j):
    return tuple(int(i == j) for i in range(n))


def plus(v, w):
    return tuple(x + y for x, y in zip(v, w))


def coordinates(n, edges):
    return tuple((unit(n, i), unit(n, j)) for i, j in edges)


def rref(rows, n, p):
    a = [[mod(x, p) for x in row] for row in rows]
    piv = []
    for j in range(n):
        k = len(piv)
        i = next((i for i in range(k, len(a)) if a[i][j]), None)
        if i is None:
            continue
        a[i], a[k] = a[k], a[i]
        t = inv(a[k][j], p)
        a[k] = [mod(t * z, p) for z in a[k]]
        for i, row in enumerate(a):
            if i != k and row[j]:
                a[i] = [mod(v - row[j] * w, p) for v, w in zip(row, a[k])]
        piv.append(j)
    return a[:len(piv)], piv


def span(cols, n, p):
    return list(map(tuple, rref(cols, n, p)[0]))


def perp(cols, n, p):
    a, piv = rref(cols, n, p)
    basis = []
    for j in range(n):
        if j in piv:
            continue
        v = list(unit(n, j))
        for row, i in zip(a, piv):
            v[i] = mod(-row[j], p)
        basis.append(tuple(v))
    return basis


def meet(u, v, n, p):
    return perp(perp(u, n, p) + perp(v, n, p), n, p)


def det_scalar(rows, p):
    """Ordinary elimination, independent of the polynomial determinant DP."""
    a = [[mod(x, p) for x in row] for row in rows]
    out = 1
    for j in range(len(a)):
        i = next((i for i in range(j, len(a)) if a[i][j]), None)
        if i is None:
            return 0
        if i != j:
            a[i], a[j] = a[j], a[i]
            out = -out
        out = mod(out * a[j][j], p)
        r = inv(a[j][j], p)
        for i in range(j + 1, len(a)):
            s = mod(a[i][j] * r, p)
            if s:
                a[i] = [mod(x - s * y, p) for x, y in zip(a[i], a[j])]
    if not p:
        assert Fraction(out).denominator == 1
    return int(out)


def wedge(pair, p):
    a, b = pair
    return tuple(tuple(mod(x * v - y * u, p) for u, v in zip(a, b))
                 for x, y in zip(a, b))


def reps(n, p):
    """One ordered vector pair for every distinct alternating summand."""
    d = {}
    for pair in product(product(range(p), repeat=n), repeat=2):
        d.setdefault(wedge(pair, p), pair)
    return tuple(d.values())


def columns(pairs, mask):
    return [v for i, pair in enumerate(pairs) if mask & (1 << i) for v in pair]


def independent(pairs, mask, n, p):
    cols = columns(pairs, mask)
    return len(span(cols, n, p)) == len(cols)



ONE = {0: 1}


def addto(a, b, p, factor=1, shift=0):
    for e, v in b.items():
        k = e + shift
        t = mod(a.get(k, 0) + factor * v, p)
        if t:
            a[k] = t
        else:
            a.pop(k, None)
    return a


def muladd(a, b, c, p, factor=1):
    if len(b) > len(c):
        b, c = c, b
    for e, x in b.items():
        addto(a, c, p, factor * x, e)
    return a


def det_poly(A, p):
    """Signed permutation expansion, sharing partial sums by column set."""
    dp = {0: ONE}
    for row in A:
        nxt = {}
        choices = [(1 << j, y) for j, y in enumerate(row) if y]
        for mask, value in dp.items():
            if value:
                for bit, y in choices:
                    if mask & bit:
                        continue
                    sign = -1 if bin(mask // (2 * bit)).count("1") % 2 else 1
                    muladd(nxt.setdefault(mask | bit, {}), value, y, p, sign)
        dp = nxt
    return dp.get((1 << len(A)) - 1, {})


def submatrix(A, I, J):
    return [[A[i][j] for j in J] for i in I]


def pf_poly(A, p):
    """Direct signed coordinate-matching expansion. Used only on small cases."""
    if not A:
        return ONE
    out = {}
    for j in range(1, len(A)):
        I = [k for k in range(1, len(A)) if k != j]
        sub = pf_poly(submatrix(A, I, I), p)
        muladd(out, A[0][j], sub, p, 1 if j % 2 else -1)
    return out


def berkowitz_coefficients(A, p):
    """Form the transformations of Section 7 in descending coefficient order.

    This test applies them in sequence. The proof balances their product.
    """
    if not A:
        return [ONE]
    tail = [row[1:] for row in A[1:]]
    col = [row[0] for row in A[1:]]
    seq = [ONE, addto({}, A[0][0], p, -1)]
    for _ in range(len(tail)):
        seq.append(addto({}, inner(A[0][1:], col, p), p, -1))
        col = [inner(row, col, p) for row in tail]
    coeffs = berkowitz_coefficients(tail, p)
    out = [{} for _ in range(len(A) + 1)]
    for j, x in enumerate(coeffs):
        for k in range(len(out) - j):
            muladd(out[j + k], x, seq[k], p)
    return out



def zeros(n):
    return [[{} for _ in range(n)] for _ in range(n)]


def multiply(A, B, p):
    n = len(A)
    out = zeros(n)
    for i, row in enumerate(A):
        for k, a in enumerate(row):
            if a:
                for j, b in enumerate(B[k]):
                    if b:
                        muladd(out[i][j], a, b, p)
    return out


def constant_left(A, B, p):
    n = len(A)
    out = zeros(n)
    for i, row in enumerate(A):
        for k, a in enumerate(row):
            if a:
                for j, b in enumerate(B[k]):
                    if b:
                        addto(out[i][j], b, p, a)
    return out


def nonzero(A):
    return any(any(row) for row in A)


def cols_coeff(A):
    for col in zip(*A):
        for e in sorted(set().union(*col)):
            yield tuple(z.get(e, 0) for z in col)


def first_column(A):
    return next((v for v in zip(*A) if any(v)), None)


def sampled_pivot(B, X, n, p):
    K = zeros(n)
    for b, x in zip(B, X):
        for i, row in enumerate(b):
            for j, a in enumerate(row):
                if a:
                    addto(K[i][j], x, p, a)

    @lru_cache(maxsize=None)
    def minor(I, J):
        if not I:
            return ONE
        ans = {}
        for k, j in enumerate(J):
            z = K[I[0]][j]
            if z:
                muladd(ans, z, minor(I[1:], J[:k] + J[k+1:]), p,
                       -1 if k % 2 else 1)
        return ans

    # Brute-force pivot choice is cheap in these small test dimensions.
    P = next(I for r in range(n - (n % 2), -1, -2)
             for I in combinations(range(n), r) if minor(I, I))
    delta = minor(P, P)
    r = len(P)
    T = zeros(n)
    if r == n:
        # The kernel is zero, so the graph is empty and T is unused.
        minor.cache_clear()
        return r, T, zeros(n)
    for ii, i in enumerate(P):
        for jj, j in enumerate(P):
            adj = minor(P[:jj] + P[jj+1:], P[:ii] + P[ii+1:])
            addto(T[i][j], adj, p, -1 if (ii + jj) % 2 else 1)
    L = multiply(T, K, p)
    for i in range(n):
        for j in range(n):
            L[i][j] = addto({}, L[i][j], p, -1)
        addto(L[i][i], delta, p)
    assert not nonzero(multiply(K, L, p))
    for j in set(range(n)).difference(P):
        assert L[j][j] == delta
    minor.cache_clear()
    return r, T, L


def inner(a, b, p):
    z = {}
    for x, y in zip(a, b):
        if x and y:
            muladd(z, x, y, p)
    return z


def groups(B, T, L, p, all_entries):
    U = [constant_left(b, L, p) for b in B]
    active = [i for i, mat in enumerate(U) if nonzero(mat)]
    inactive = tuple(i for i in range(len(B)) if i not in active)
    Y = {i: multiply(T, U[i], p) for i in active}
    adj = {i: set() for i in active}
    for i, j in combinations(active, 2):
        if all_entries:
            coords = multiply(list(zip(*Y[i])), U[j], p)
            hit = nonzero(coords)
            if hit:
                assert nonzero(multiply(list(zip(*Y[j])), U[i], p))
        else:
            # Equivalent spanning-column test on a full generic rank sample.
            ai, bj = first_column(Y[i]), first_column(U[j])
            hit = bool(ai and bj and inner(ai, bj, p))
        if hit:
            adj[i].add(j)
            adj[j].add(i)
    components = []
    while adj:
        stack = [min(adj)]
        part = []
        while stack:
            i = stack.pop()
            if i in adj:
                part.append(i)
                stack.extend(adj.pop(i))
        components.append(tuple(sorted(part)))
    return inactive, components




def mv(A, v, p):
    return tuple(mod(sum(x*y for x, y in zip(row, v)), p) for row in A)


def extend(initial, extra, n, p):
    rows = list(initial)
    out = []
    for v in extra:
        if len(span(rows + [v], n, p)) > len(rows):
            out.append(v)
            rows.append(v)
    return out


def solve_columns(cols, target, p):
    k = len(cols)
    rows = list(zip(*(list(cols) + [target])))
    a, piv = rref(rows, k + 1, p)
    assert k not in piv, ("inconsistent", k, len(rows))
    out = [0]*k
    for j, row in zip(piv, a):
        out[j] = row[-1]
    assert mv(list(zip(*cols)), out, p) == tuple(target) if cols else not any(target)
    return out


def linear_matrix(n, terms, p):
    out = zeros(n)
    for a, mon in terms:
        for i, row in enumerate(a):
            for j, x in enumerate(row):
                if x:
                    addto(out[i][j], mon, p, x)
    return out


def num_sum(n, terms, p):
    M = [[0]*n for _ in range(n)]
    for c, a in terms:
        for i in range(n):
            for j in range(n):
                M[i][j] = mod(M[i][j] + c*a[i][j], p)
    return M


def singular_case(n, A, pairs, p):
    """Reconstruct (7) by solving independently for constant bivectors.
    Check (8), the relation dimension, the residual image, and the gain.
    No finite-field random evaluation is used for a generic rank.
    """
    B = [wedge(z, p) for z in pairs]
    X = [{(3*n+3)**i: 1} for i in range(len(B))]
    r, T, L = sampled_pivot([A]+B, [ONE]+X, n, p)
    if r == n:
        return None
    D = span(list(cols_coeff(L)), n, p)
    H = perp(D, n, p)
    inactive, comps = groups(B, T, L, p, all_entries=True)
    for i in inactive:
        assert not extend(H, pairs[i], n, p)

    def pairing(KL):
        return [[sum_polys(row, h, p) for row in zip(*KL)] for h in D]

    U, lifted, pieces, rs = [], [], [], []
    for comp in comps:
        planes = [v for i in comp for v in pairs[i]]
        U += meet(planes, H, n, p)
        S = extend(H, planes, n, p)
        rs.append(len(S))
        assert len(S) % 2
        pieces += S
        # Coordinates in Q, projected by D.  Solve D^t (A_c+P_c) L = 0.
        basis = [wedge(pair, p) for pair in combinations(S, 2)]
        images = [pairing(constant_left(a, L, p)) for a in basis]
        var = linear_matrix(n, ((B[i], X[i]) for i in comp), p)
        rhs = pairing(multiply(var, L, p))
        cols = [[] for _ in basis]
        target = []
        for j, row in enumerate(rhs):
            for k, poly in enumerate(row):
                entries = [a[j][k] for a in images]
                for e in sorted(set().union(poly, *entries)):
                    target.append(mod(-poly.get(e, 0), p))
                    for column, a in zip(cols, entries):
                        column.append(a.get(e, 0))
        co = solve_columns(cols, target, p)
        assert len(span(cols, len(target), p)) == len(cols)
        lifted.extend(zip(co, basis))
    residual = num_sum(n, [(1, A)] + [(-c, b) for c, b in lifted], p)
    U += [mv(residual, v, p) for v in D]
    assert not extend(H, U, n, p)
    a = len(span(U, n, p))
    total = len(span(H + pieces, n, p))
    ell = len(H) + sum(rs) - total
    count = len(rs) + n - total
    K = linear_matrix(n, [(A, ONE)] + list(zip(B, X)), p)
    projected = [[sum_polys([sum_polys(row, v, p) for row in K], u, p)
                  for v in D] for u in D]
    rbar = next(k for k in range(len(D) - len(D) % 2, -1, -2)
                if any(pf_poly(submatrix(projected, I, I), p)
                       for I in combinations(range(len(D)), k)))
    assert rbar == sum(t-1 for t in rs)
    u = r - len(H) - rbar
    assert 0 <= a <= u
    assert n-r == count-ell-u
    assert count-ell-a >= n-r >= 2
    return (int(any(c for c, _ in lifted)), int(ell > 0), int(a > 0),
            int(any(t >= 3 for t in rs)), int(bool(inactive)))


def sum_polys(items, coeffs, p):
    z = {}
    for item, c in zip(items, coeffs):
        if c:
            addto(z, item, p, c)
    return z


def algebra_tests():
    stats = [0]*5
    total = singular = 0

    def check(n, const, pairs, p):
        nonlocal total, singular
        A = num_sum(n, [(c, wedge(v, p)) for c, v in const], p)
        result = singular_case(n, A, pairs, p)
        total += 1
        if result is not None:
            singular += 1
            for i, t in enumerate(result):
                stats[i] += t

    # All constants on three ordinary coordinates, one star, two arguments.
    for a, b, c in product(range(8), repeat=3):
        u = [unit(4, i) for i in range(4)]
        edges = list(combinations(u[1:], 2))
        const = [(1, e) for i, e in enumerate(edges) if a >> i & 1]
        args = [(u[0], (0, x & 1, (x >> 1) & 1, (x >> 2) & 1)) for x in (b, c) if x]
        check(4, const, args, 2)
    for p in (2, 3, 5):
        u = [unit(8, i) for i in range(8)]
        # Two independent odd three-dimensional factors plus a constant edge.
        check(8, [(1, (u[i], u[i+1])) for i in (2, 4, 6)],
              [(u[i], u[j]) for i, j in ((0, 2), (0, 3), (1, 4), (1, 5))], p)
        # Three independent stars compete on a common ordinary line.
        check(8, [(1, (u[5], u[6]))], [(u[i], u[4]) for i in range(3)], p)
        # Disjoint star planes sharing a quotient coordinate.
        check(8, [], [(u[i], u[j]) for i in (0, 1, 2) for j in (3, 4)], p)
        check(8, [], [(u[0], u[3]), (u[1], u[3]), (u[2], u[4])], p)
        # Random sparse stars, with a mix of isolated and connected arguments.
        rng = Random(2701+p)
        for it in range(160):
            n = 6 if it < 140 else 8
            k = 1 + rng.randrange(min(4, n-1))
            v = [unit(n, i) for i in range(n)]
            const = [(rng.randrange(1, p), e) for e in combinations(v[k:], 2)
                     if rng.randrange(4) == 0]
            args = []
            for j in range(k):
                for _ in range(rng.randrange(3)):
                    x = tuple(0 if i < k or rng.randrange(2) else rng.randrange(1, p)
                              for i in range(n))
                    if any(x):
                        args.append((v[j], x))
            check(n, const, args, p)
    print("star pencils, singular, nonzero Ac/relations/U/odd >=3/inactive:",
          total, singular, stats, flush=True)
    assert all(stats)


def pf_number(A, p):
    @lru_cache(maxsize=None)
    def rec(I):
        if not I:
            return 1
        ans = 0
        for k, j in enumerate(I[1:]):
            a = A[I[0]][j]
            if a:
                ans += (-1 if k % 2 else 1) * a * rec(I[1:k+1] + I[k+2:])
        return mod(ans, p)
    return rec(tuple(range(len(A))))


def matprod(A, B, p):
    return [list(row) for row in zip(*(mv(A, c, p) for c in zip(*B)))]


def wire_tests():
    # Two adjacent odd sites, each with a star and two ordinary coordinates.
    # All graph matchings cross once. Work in characteristic two here.
    def matrix(data):
        return (data[:2], data[2:])

    def support(u, v, C):
        M = [[0]*6 for _ in range(6)]
        for i in range(2):
            M[0][1+i] = M[1+i][0] = u[i]
            M[3][4+i] = M[4+i][3] = v[i]
            for j in range(2):
                M[1+i][4+j] = M[4+j][1+i] = C[i][j]
        mult = sum(u[i]*v[j]*C[1-i][1-j] for i, j in product(range(2), repeat=2))
        assert mult % 2 == pf_number(M, 2)
        return mult

    vectors = list(product(range(2), repeat=2))
    mats = [matrix(d) for d in product(range(2), repeat=4)]
    gl = [g for g in mats if det_scalar(g, 2)]
    count = cancels = 0
    for U, V in product(product(vectors, repeat=2), repeat=2):
        for C in mats:
            d = [support(u, v, C) for u in U for v in V]
            costs = [0, 1, 2, 3]
            if not any(x % 2 for x in d):
                continue
            w = min(c for c, x in zip(costs, d) if x % 2)
            count += 1
            if min(c for c, x in zip(costs, d) if x) == w:
                continue
            cancels += 1
            repaired = False
            for g, h in product(gl, repeat=2):
                C1 = matprod(matprod(g, C, 2), list(zip(*h)), 2)
                d1 = [support(mv(g, u, 2), mv(h, v, 2), C1) for u in U for v in V]
                assert [x % 2 for x in d1] == [x % 2 for x in d]
                if min(c for c, x in zip(costs, d1) if x) == w:
                    repaired = True
                    break
            assert repaired
    # The local increments of (9), including an unrestricted end.
    for b, bp, site_a, site_b, xa, xb in product((-1, 0), (-1, 0),
                                                 (0, 1), (0, 1), (-1, 0), (-1, 0)):
        for da, db in product(range(3), repeat=2):
            if (b and site_a) or (bp and site_b):
                continue
            if da > site_a + 1 or db > site_b + 1:
                continue
            if xa + da <= -b or xb + db <= -bp:
                assert xa+da + xb+db + b+bp-2 <= 0
    assert cancels
    print("nonzero two-site tensors, cancelled minima repaired:", count, cancels, flush=True)


def quotient_lift_tests():
    # Lift a sampled alternating matrix through an arbitrary quotient.
    # Add relations with complementary partners, then alter individual lifts
    # by unrelated kernel components. Include interactions with actual stars.
    rng = Random(871)
    checked = 0
    for p, n, ell in product((2, 3, 5), (4, 6), (1, 2)):
        for _ in range(10):
            units = [unit(n, i) for i in range(n)]
            rel = [tuple([0, 0]+[rng.randrange(p) for j in range(n-2)]+
                         list(unit(ell, i))+[0]*ell) for i in range(ell)]
            N = n+2*ell

            def lift(x):
                y = list(x)+[0]*(2*ell)
                for u in rel:
                    c = rng.randrange(p)
                    y = [mod(a+c*b, p) for a, b in zip(y, u)]
                return y

            words = [(i, j) for i in (0, 1) for j in range(2, n)]
            words += list(combinations(range(2, n), 2))
            old = []
            new = [(1, wedge((r, unit(N, n+ell+i)), p)) for i, r in enumerate(rel)]
            for i, j in words:
                c = rng.randrange(p)
                old.append((c, wedge((units[i], units[j]), p)))
                v = unit(N, i) if i < 2 else lift(units[i])
                new.append((c, wedge((v, lift(units[j])), p)))
            f0 = pf_number(num_sum(n, old, p), p)
            f1 = pf_number(num_sum(N, new, p), p)
            assert f1 == mod((-1)**(ell*(ell-1)//2)*f0, p)
            checked += 1
    print("relation-pair Pfaffian comparisons:", checked, flush=True)


def bases(pairs, n, p):
    out = {}
    for I in combinations(range(len(pairs)), n//2):
        mask = sum(1 << i for i in I)
        val = det_scalar(columns(pairs, mask), p)
        if val:
            out[mask] = val
    return out


def cost(mask, w):
    return sum(a for i, a in enumerate(w) if mask >> i & 1)


def minimize(F, w):
    val = min(cost(s, w) for s in F)
    return [s for s in F if cost(s, w) == val]


def digit(m, q):
    assert 2 <= q <= (m+2)**510
    return [pow(256*(m+2)+1, i, q) for i in range(m)]


def isolating_digits(F, m):
    # For the tiny explicit supports in this test, find a modulus separating
    # ALL pairs on the current face. That stronger requirement is only for
    # the test. No enumeration of the theoretical full list is attempted.
    for q in range(2, 100000):
        d = digit(m, q)
        if len({cost(s, d) for s in F}) == len(F):
            return d
    raise AssertionError("test menu exhausted")


def star_gadget(pairs, n, mask, p):
    m = len(pairs)
    k = n+4*m
    z = [[0]*k for _ in range(k)]

    def edge(i, j, val):
        z[i][j] = mod(z[i][j] + val, p)
        z[j][i] = mod(z[j][i] - val, p)

    for i, (a, b) in enumerate(pairs):
        l = n + 4*i
        for j in range(n):
            edge(j, l, a[j])
            edge(j, l+1, b[j])
        edge(l+2, l+1, 1)
        edge(l+3, l+2 if mask >> i & 1 else l, 1)
    return pf_number(z, p)


def search_case(pairs, n0, p, counter, gadgets=False):
    n = n0 + n0 % 2
    m0 = len(pairs)
    orig = [tuple(tuple(v)+(0,)*(n-n0) for v in pair) for pair in pairs]
    aug = orig + list(coordinates(n, combinations(range(n), 2)))
    m = len(aug)
    oracle = [s for s in range(1 << m0) if independent(pairs, s, n0, p)]
    opt = max(bin(s).count("1") for s in oracle)
    F = bases(aug, n, p)
    assert sorted({s & ((1 << m0)-1) for s in F}) == oracle
    if gadgets:
        for s in range(1 << m0):
            a = star_gadget(orig, n, s, p)
            b = F.get(s, 0)
            assert a == b or a == mod(-b, p)
            counter[4] += 1
    padding = [0]*m0+[1]*(m-m0)
    best = minimize(F, padding)
    assert all(bin(s & ((1 << m0)-1)).count("1") == opt for s in best)
    # Padding, the first unit-separating digit, and a digit from (15).
    sep = isolating_digits(best, m)
    P = (m+2)**510
    base = m*P+1
    good = [a*base**2+b*base+c for a, b, c in zip(padding, digit(m, 2), sep)]
    assert len(minimize(F, good)) == 1
    mats = [wedge(pair, p) for pair in aug]
    top = -1
    for w in ([0]*m, digit(m, 5), good):
        leading = minimize(F, w)
        D = []
        for omit in [-1]+list(range(m)):
            if omit >= 0 and not D[0]:
                D.append(D[0])
                continue
            K = linear_matrix(n, ((a, {w[j]: 1}) for j, a in enumerate(mats) if j != omit), p)
            g = det_poly(K, p)
            if omit == -1 and (n <= 4 or w == [0]*m):
                coeff = berkowitz_coefficients(K, p)[-1]
                assert coeff == g
            pf = {}
            for s, c in F.items():
                if omit < 0 or not s >> omit & 1:
                    addto(pf, {cost(s, w): c}, p)
            assert g == muladd({}, pf, pf, p)
            D.append(g)
            counter[3] += 1
        counter[1] += 1
        if not D[0]:
            assert len(leading) > 1
            counter[5] += 1
            continue
        h = min(D[0])
        chosen = sum(1 << i for i, g in enumerate(D[1:]) if h not in g)
        if len(leading) == 1:
            assert chosen == leading[0]
            counter[2] += 1
        if chosen in F:
            s = chosen & ((1 << m0)-1)
            assert s in oracle
            top = max(top, bin(s).count("1"))
    assert top == opt
    counter[0] += 1


def search_tests():
    results = [0]*6
    for n, k in ((2, 3), (3, 3)):
        for pairs in combinations_with_replacement(reps(n, 2), k):
            search_case(pairs, n, 2, results, True)
    rng = Random(9908)
    for p in (2, 3, 5, 0):
        for i in range(24):
            n = 5 if i in (3, 7) else (3, 4, 4)[i % 3]
            m = 3+i % 3
            pairs = [[tuple(rng.randrange(-2, 3) for j in range(n))
                      for _ in range(2)] for _ in range(m)]
            search_case(pairs, n, p, results, True)
    # Two odd cycles, and a pair of tied squares as cancellation examples.
    for n, edges in [(6, ((0,1),(1,2),(2,0),(3,4),(4,5),(5,3))),
                     (8, ((0,1),(1,2),(3,0),(2,3),(4,5),(5,6),(7,4),(6,7)))]:
        search_case(coordinates(n, edges), n, 2, results)
    print("search inputs/trials/isolated/determinants/gadgets/zero trials:", results, flush=True)


def state_ids(F, side):
    # Components of the row-column support, computed on nonzero entries.
    parents = {s: s for s in F}

    def root(s):
        while s != parents[s]:
            s = parents[s]
        return s

    for mask in (side, ~side):
        witness = {}
        for s in F:
            v = witness.setdefault(s & mask, s)
            a, b = root(s), root(v)
            parents[a] = b
    return {s: root(s) for s in F}


def tree_tests():
    # Degree-three and higher local equations restricted to a refined node.
    # The old node has four binary directions.  In the refined tree two
    # disjoint groups (one possibly empty) are the exterior directions.
    # Differences in their full state blocks are set to zero.  Test all
    # rational local row equations, including those not chosen as costs.
    rng = Random(5011)
    pool = [list(I) for k in range(1, 5)
            for I in combinations((0, 3, 5, 6), k)]
    pool += [[s for s in range(16) if bin(s).count("1") % 2 == 0 and rng.randrange(2)]
             for _ in range(24)]
    pool += [[0, 3, 12, 15], [3, 5, 6, 9, 10, 12], [0, 15]]
    checked = states = 0
    for F in pool:
        if not F:
            continue
        bit = {s: tuple(s >> j & 1 for j in range(4)) for s in F}
        eq = perp([tuple(x-y for x, y in zip(bit[s], bit[F[0]])) for s in F], 4, 0)
        prior = [state_ids(F, mask) for mask in range(16)]
        for w in [(0,)*4, (1, -1, 0, 0), (1, 1, 1, 1), (1, 0, -1, 0)]:
            G = minimize(F, w)
            after = [state_ids(G, mask) for mask in range(16)]
            for mask in range(16):
                for s, t in combinations(G, 2):
                    if after[mask][s] == after[mask][t]:
                        assert prior[mask][s] == prior[mask][t]
                        assert cost(s & mask, w) == cost(t & mask, w)
                        states += 1
            for left, right in [(3, 8), (12, 0), (6, 1), (8, 4), (1, 2)]:
                # Difference combinations with zero exterior incidence.
                constraints = []
                for ext in (left, right):
                    for a in set(after[ext].values()):
                        constraints.append(tuple(int(after[ext][s] == a) for s in G))
                for d in perp(constraints, len(G), 0):
                    kept = tuple(sum(c*bit[s][j] for s, c in zip(G, d))
                                 if not (left | right) >> j & 1 else 0 for j in range(4))
                    assert not any(mv(eq + [w], kept, 0))
                checked += 1
    print("refinement equation tests, equal-state pairs:", checked, states, flush=True)

    # Gauge two opposite branches by minimum-cost independent messages.
    # Check the whole array, not just its minimum cost.
    tried = cancelled = 0
    for p in (2, 3, 5):
        for _ in range(100):
            def randvec():
                return tuple(rng.randrange(p) for j in range(3))

            U, V = [[randvec() for _ in range(4)] for _ in range(2)]
            core = [[randvec() for _ in range(3)] for _ in range(4)]
            weights = [rng.randrange(-3, 4) for i in range(6)]
            val = [[cost(i, weights[j:j+2]) for i in range(4)] for j in (0, 2, 4)]

            def pair(u, M, v):
                return mod(sum(a*b for a, b in zip(u, mv(M, v, p))), p)
            array = {(i, j, h): pair(U[i], core[j], V[h])
                     for i, j, h in product(range(4), repeat=3)}
            if not any(array.values()):
                continue

            def greedy(X, w):
                chosen = []
                for i in sorted(range(4), key=w.__getitem__):
                    if len(span([X[k] for k in chosen]+[X[i]], 3, p)) > len(chosen):
                        chosen.append(i)
                coeff = [solve_columns([X[k] for k in chosen], x, p) for x in X]
                for i, a in enumerate(coeff):
                    assert all(w[k] <= w[i] for k, t in zip(chosen, a) if t)
                return chosen, coeff

            I, R = greedy(U, val[0])
            H, S = greedy(V, val[2])
            def score(e):
                return sum(v[k] for k, v in zip(e, val))
            best = min(score(e) for e, x in array.items() if x)
            assert best == min(score((i, j, h)) for i, j, h in product(I, range(4), H)
                               if array[i, j, h])
            for (i, j, h), x in array.items():
                terms = [(R[i][a]*array[r, j, t]*S[h][b], r, t)
                         for a, r in enumerate(I) for b, t in enumerate(H)]
                assert mod(sum(c for c, r, t in terms), p) == x
                cancelled += int(x == 0 and any(c % p for c, _, _ in terms))
                z = sum(c for c, r, t in terms if score((r, j, t)) == best and
                        val[0][i] == val[0][r] and val[2][h] == val[2][t])
                assert mod(z, p) == (x if score((i, j, h)) == best else 0)
                tried += 1
    assert cancelled
    print("greedy tensor comparisons, cancelled entries:", tried, cancelled, flush=True)


def signed_walk_tests():
    # Test the bounded-piece encoding on integer kernels with free ends,
    # both signs, and a projection that kills short nonzero walks.
    rng = Random(351)
    count = pieces = invisible = 0
    for _ in range(80):
        m = 6
        columns = []
        for j in range(m):
            occupied = set(rng.sample(range(3), rng.randrange(1, 3)))
            columns.append(tuple(rng.choice((-1, 1)) if r in occupied else 0
                                 for r in range(3)))
        lengths = [rng.randrange(1, 4) for j in range(m)]
        B = [rng.randrange(-1, 2) for i in range(m)]
        matrix = list(zip(*columns))
        # All length < 6 vectors, represented by walks via cancellation at rows.
        def bounded(k, budget):
            if k == m:
                yield ()
                return
            bound = budget//lengths[k]
            for x in range(-bound, bound+1):
                for tail in bounded(k+1, budget-abs(x)*lengths[k]):
                    yield (x,)+tail

        vals = []
        def length(d):
            return sum(abs(a)*b for a, b in zip(d, lengths))
        def image(d):
            return sum(a*b for a, b in zip(d, B))
        for d in bounded(0, 5):
            if any(d) and not any(mv(matrix, d, 0)):
                vals.append(d)
        D = min([length(d) for d in vals if image(d)]+[6])
        D = min(D, 3)
        seen = {}
        for d in vals:
            if not image(d):
                invisible += 1
                continue
            if length(d) >= 2*D:
                continue
            count += 1
            copies = [(j, 1 if x > 0 else -1) for j, x in enumerate(d)
                      for z in range(abs(x))]
            adj = [[] for x in copies]
            for r in range(3):
                ends = [[i for i, (j, sig) in enumerate(copies)
                         if sig*columns[j][r] == sign] for sign in (-1, 1)]
                assert len(ends[0]) == len(ends[1])
                for i, j in zip(*ends):
                    adj[i].append(j)
                    adj[j].append(i)
            unseen = set(range(len(copies)))
            carried = []
            while unseen:
                i = min(unseen, key=lambda t: len(adj[t]))
                path = []
                while i is not None:
                    unseen.remove(i)
                    path.append(copies[i])
                    i = next((j for j in adj[i] if j in unseen), None)
                vector = [sum(sign for j, sign in path if j == k) for k in range(m)]
                assert not any(mv(matrix, vector, 0))
                if image(vector):
                    carried.append((path, vector))
            assert len(carried) == 1 and image(carried[0][1]) == image(d)
            path = carried[0][0]
            for a in range(len(path)):
                for b in range(a+1, len(path)+1):
                    u = [sum(sign for j, sign in path[a:b] if j == k) for k in range(m)]
                    bd = mv(matrix, u, 0)
                    assert sum(map(abs, bd)) <= 2
                    if 2*length(u) < D:
                        assert seen.setdefault(bd, image(u)) == image(u)
                        pieces += 1
    assert count and pieces and invisible
    print("visible walks, short pieces, zero images:", count, pieces, invisible, flush=True)


@lru_cache(maxsize=None)
def incidence_witness(tuples):
    """Find the rows of Lemma 4 independently, by finite search on 3 slots."""
    arity = len(tuples[0])
    blocks = [sorted({t[i] for t in tuples}) for i in range(arity)]
    columns = [(i, a) for i, block in enumerate(blocks) for a in block]
    d = len(columns)
    inds = [tuple(columns.index((i, a)) for i, a in enumerate(t)) for t in tuples]
    X = [tuple(int(j in idx) for j in range(d)) for idx in inds]
    diffs = [tuple(a-b for a, b in zip(x, X[0])) for x in X[1:]]
    position_rows = [tuple(int(i == j) for j, a in columns) for i in range(arity)]
    need = d - len(span(diffs, d, 0)) - arity
    if not need:
        return 0
    candidates = []
    for row in product((-1, 0, 1), repeat=d):
        if next((z for z in row if z), 0) != 1:
            continue
        if len({sum(row[j] for j in idx) for idx in inds}) != 1:
            continue
        mask = sum(1 << j for j, x in enumerate(row) if x)
        candidates.append((bin(mask).count("1"), mask, row))
    candidates.sort()

    def choose(start, used, rows, left):
        if not left:
            return rows
        for i in range(start, len(candidates)):
            _, mask, row = candidates[i]
            if mask & used:
                continue
            extended = rows + [row]
            if len(span(extended, d, 0)) != len(extended):
                continue
            found = choose(i+1, used | mask, extended, left-1)
            if found is not None:
                return found
        return None
    certificate = choose(0, 0, position_rows, need)
    assert certificate, tuples
    assert all(sum(abs(z) for z in c) <= 2 for c in zip(*certificate))
    assert all(not any(mv(certificate, u, 0)) for u in diffs)
    assert len(perp(certificate, d, 0)) == len(span(diffs, d, 0))
    return need


def incidence_tests():
    rng = Random(1338)
    checked = extra = largest = 0
    # Three positions admit no proper split. Allow full index choices,
    # which is stronger here than merging indices of a state.
    for p in (2, 3, 5):
        for t in range(215):
            d = 3 if t % 2 == 0 else 5
            k = 3 if t % 3 != 0 else 2
            A = [[0]*(3+d) for _ in range(3+d)]
            for i, j in combinations(range(3, 3+d), 2):
                z = rng.randrange(p)
                A[i][j], A[j][i] = z, -z
            U = [[tuple(rng.randrange(p) if rng.randrange(3) else 0
                        for h in range(d)) for j in range(k)] for i in range(3)]
            F = []
            for idx in product(range(k), repeat=3):
                for i, a in enumerate(idx):
                    for j, z in enumerate(U[i][a], start=3):
                        A[i][j], A[j][i] = z, -z
                if pf_number(A, p):
                    F.append(idx)
            if F:
                r = incidence_witness(tuple(F))
                checked += 1
                extra += int(r > 0)
                largest = max(largest, r)
    assert largest >= 2
    print("trivalent tensors, needing extra rows, most extra rows:",
          checked, extra, largest, flush=True)


def odd_face_tests():
    # K6, two odd shores. Costs put the entire one-crossing family first.
    I = [(0,1), (1,2), (0,2)]
    J = [(3,4), (4,5), (3,5)]
    edges = I + J + list(product(range(3), range(3,6)))
    pairs = coordinates(6, edges)
    F = bases(pairs, 6, 2)
    G = minimize(F, [0]*6+[1]*9)
    assert (len(F), len(G)) == (15, 9)
    A, B = state_ids(G, 7), state_ids(G, 56)
    assert len(set(A.values())) == len(set(B.values())) == 3
    for s, t in product(G, repeat=2):
        assert (A[s] == A[t]) == ((s & 7) == (t & 7))
        assert (B[s] == B[t]) == ((s & 56) == (t & 56))
    # Actual digit refinement, including tied digits.
    for q in range(2, 101):
        H = minimize(G, digit(15, q))
        for side, old in [(7, A), (56, B)]:
            Q = state_ids(H, side)
            for s, t in combinations(H, 2):
                if Q[s] == Q[t]:
                    assert old[s] == old[t]
    print("K6 basis counts before/after odd-cut cost, boundary states:",
          len(F), len(G), len(set(A.values())), len(set(B.values())), flush=True)


if __name__ == "__main__":
    algebra_tests()
    wire_tests()
    quotient_lift_tests()
    tree_tests()
    incidence_tests()
    signed_walk_tests()
    odd_face_tests()
    search_tests()
    print("PASS")

