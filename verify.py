"""Exact hostile controls for the Bell rank theorem. Requires SymPy."""
from math import comb, factorial

import sympy as sp


def stirling_rows(limit):
    row = [1]
    yield row
    for n in range(1, limit + 1):
        row = [0] + [
            (k * row[k] if k < n else 0) + row[k - 1] for k in range(1, n + 1)
        ]
        yield row


def check_weights():
    """Use block counts directly, independently of the parameter recurrence."""
    rows = list(stirling_rows(27))
    c, v = sp.symbols("c v")  # v = 1/(a*x)
    A, H = sp.Integer(1), sp.Integer(0)
    for h in range(7):
        for scale, weight in [(2, -1), (-1, 3), (1, sp.I)]:
            A_c = sp.Poly(A.subs(c, weight), v)
            H_c = sp.Poly(H.subs(c, weight), v)
            a = sp.Integer(scale)
            touches = [a**n * sum(s * weight**k for k, s in enumerate(row))
                       for n, row in enumerate(rows)]
            for n in range(-h, 20):
                lhs = 0 if n < 0 else a**n * sum(k**h * weight**k * s for k, s in enumerate(rows[n]))
                rhs = sum(A_c.nth(j) * a**(-j) * touches[n + j]
                          for j in range(h + 1) if n + j >= 0)
                if n <= 0:
                    rhs += H_c.nth(-n) * a**n
                assert sp.expand(rhs - lhs) == 0
        A, H = (sp.expand(c * sp.diff(A, c) + (v - c) * A),
                sp.expand(c * sp.diff(H, c) - v * A))
    for n in range(1, 20):
        a = [sum(row) for row in rows[:n + 1]]
        b = [sum((-1)**k * s for k, s in enumerate(row)) for row in rows[:n + 1]]
        assert sum(comb(n, k) * a[k] * b[n - k] for k in range(n + 1)) == 0
        if n == 2:
            assert sum(a[k] * b[n - k] for k in range(n + 1)) == 1


def check_panels():
    """The periodic-indicator matrix can be ranked over Q without complex roots."""
    for moduli in [(4, 6), (2, 4, 6), (3, 4, 5), (4, 6, 8), (1, 6, 6)]:
        period = int(sp.ilcm(*moduli))
        matrix = sp.Matrix([[int(k % m == j) for k in range(period)]
                            for m in moduli for j in range(m)])
        orders = {d for m in moduli for d in sp.divisors(m)}
        rank = sum(sp.totient(d) for d in orders)
        assert matrix.rank() == rank
        if moduli == (4, 6):
            assert rank == 8
            for parity in [0, 1]:
                row = sp.Matrix([[(-1 if i >= 4 else 1) * int(i % 2 == parity)
                                  for i in range(10)]])
                assert row * matrix == sp.zeros(1, period)

    # Evaluate the two Fourier filters at +/-1 and 1,i,-1,-i.
    # Direct counts include empty as well as impossible small cells.
    for n, row in enumerate(stirling_rows(15)):
        for i in range(2):
            for j in range(4):
                direct = sum(s for k, s in enumerate(row) if n % 2 == i and k % 4 == j)
                filtered = sum(a**(n-i) * sum(s * c**(k-j) for k, s in enumerate(row))
                               for a in (sp.S.One, sp.S.NegativeOne)
                               for c in (sp.S.One, sp.I, sp.S.NegativeOne, -sp.I))
                assert sp.expand(filtered) == 8 * direct

def check_corner():
    """Independent integration on a clipped simplex for a repeated jet.

    b=1, Y=1/u, P=u^-M(Y^2-u^-2)+u^-(M+1)(DY+u^-2).
    A sharp cutoff is sufficient on the open terminal interval.  Its location
    stays fixed during differentiation, as it must in the smooth proof.
    """
    x, s, t = sp.symbols("x s t")
    L = 4
    for M in (0, 1, 3):
        # The two clipped unit inputs have overlap length s for s<L, and 2L-s
        # for L<s<2L. The clipped derivative input is -s on [0,L].
        coeff = (x - s)**M / factorial(M)
        clipped_square = sp.integrate(coeff * s, (s, 0, L)) + sp.integrate(coeff * (2*L-s), (s, L, x))
        clipped_derivative = -sp.integrate((x-s)**(M+1) * s / factorial(M+1), (s, 0, L))
        germ_terms = -x**(M+2)/factorial(M+2) + x**(M+3)/factorial(M+3)
        forcing = clipped_square + clipped_derivative + germ_terms
        corner = sp.integrate((x-t)**(M+1) * (2-t) / factorial(M+1), (t, L, x))
        assert sp.expand(forcing + corner) == 0
        assert sp.expand(sp.diff(forcing, x, M+2) + 2 - x) == 0


if __name__ == "__main__":
    check_weights()
    check_panels()
    check_corner()
    print("Exact checks passed for recurrent weights, reciprocal Touchard inputs, five residue panels, and three corner identities.")
