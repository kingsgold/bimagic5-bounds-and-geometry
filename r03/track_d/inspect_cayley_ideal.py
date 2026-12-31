#!/usr/bin/env python3
"""Inspect the Cayley ideal of W subset O^-(1_5^perp) in A^6 and P^6."""

from fractions import Fraction
import time

# 6 variables: k01, k02, k03, k12, k13, k23
# Represent multivariate polynomials over Q or F_p as dict {mon_tuple: int_or_frac}

def poly_add(a, b, s=1):
    res = dict(a)
    for m, c in b.items():
        v = res.get(m, 0) + s * c
        if v == 0:
            res.pop(m, None)
        else:
            res[m] = v
    return res

def poly_mul(a, b):
    res = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            m = tuple(x + y for x, y in zip(ma, mb))
            v = res.get(m, 0) + ca * cb
            if v == 0:
                res.pop(m, None)
            else:
                res[m] = v
    return res

def poly_mod(a, p):
    res = {}
    for m, c in a.items():
        v = c % p
        if v != 0:
            res[m] = v
    return res

def poly_mul_mod(a, b, p):
    res = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            m = tuple(x + y for x, y in zip(ma, mb))
            v = (res.get(m, 0) + ca * cb) % p
            if v == 0:
                res.pop(m, None)
            else:
                res[m] = v
    return res

def poly_add_mod(a, b, s, p):
    res = dict(a)
    for m, c in b.items():
        v = (res.get(m, 0) + s * c) % p
        if v == 0:
            res.pop(m, None)
        else:
            res[m] = v
    return res

def var_poly(idx, n=6, coeff=1):
    e = [0]*n
    e[idx] = 1
    return {tuple(e): coeff}

def const_poly(c, n=6):
    if c == 0:
        return {}
    return {(0,)*n: c}

def det_mat(M, nvars=6):
    """Exact Bareiss/Laplace determinant for 4x4 or 5x5 polynomial matrix."""
    n = len(M)
    if n == 1:
        return M[0][0]
    if n == 2:
        return poly_add(poly_mul(M[0][0], M[1][1]), poly_mul(M[0][1], M[1][0]), -1)
    res = {}
    for c in range(n):
        if not M[0][c]:
            continue
        sub = [[M[r][j] for j in range(n) if j != c] for r in range(1, n)]
        term = poly_mul(M[0][c], det_mat(sub, nvars))
        res = poly_add(res, term, 1 if c % 2 == 0 else -1)
    return res

def adj_mat(M, nvars=6):
    n = len(M)
    adj = [[{} for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            sub = [[M[r][c] for c in range(n) if c != j] for r in range(n) if r != i]
            d = det_mat(sub, nvars)
            adj[j][i] = d if (i + j) % 2 == 0 else poly_add({}, d, -1)
    return adj

def main():
    t0 = time.time()
    # Build K (5x5)
    # vars: k01, k02, k03, k12, k13, k23
    K = [[{} for _ in range(5)] for _ in range(5)]
    pairs = [(0,1,0), (0,2,1), (0,3,2), (1,2,3), (1,3,4), (2,3,5)]
    for i, j, v in pairs:
        K[i][j] = var_poly(v, 6, 1)
        K[j][i] = var_poly(v, 6, -1)
    for i in range(4):
        s = {}
        for j in range(4):
            s = poly_add(s, K[i][j], -1)
        K[i][4] = s
        K[4][i] = poly_add({}, s, -1)

    I_plus_K = [[poly_add(const_poly(1 if i == j else 0, 6), K[i][j], 1) for j in range(5)] for i in range(5)]
    I_minus_K = [[poly_add(const_poly(1 if i == j else 0, 6), K[i][j], -1) for j in range(5)] for i in range(5)]

    D = det_mat(I_plus_K)
    print("D = det(I+K): terms =", len(D), "deg =", max(sum(m) for m in D))
    # Check adj(I+K)
    adj = adj_mat(I_plus_K)
    # Numerator U_num = (I - K) * adj(I + K) = 2 * adj(I + K) - D * I
    U_num = [[{} for _ in range(5)] for _ in range(5)]
    for i in range(5):
        for j in range(5):
            p = poly_add({}, adj[i][j], 2)
            if i == j:
                p = poly_add(p, D, -1)
            U_num[i][j] = p

    # Verify (I + K) * U_num == D * (I - K) at a random point or symbolically
    # Q_num = P_odd * U_num (swaps rows 0 and 1)
    Q_num = [U_num[1], U_num[0], U_num[2], U_num[3], U_num[4]]

    # 1. Tr(Q) = 1 => sum Q_num[i][i] - D = 0
    f1 = poly_add({}, D, -1)
    for i in range(5):
        f1 = poly_add(f1, Q_num[i][i], 1)

    # 2. Tr(P_anti Q) = 1 => sum Q_num[i][4-i] - D = 0
    f2 = poly_add({}, D, -1)
    for i in range(5):
        f2 = poly_add(f2, Q_num[i][4-i], 1)

    # 3. sum Q_ii^2 = 1 => sum Q_num[i][i]^2 - D^2 = 0
    D2 = poly_mul(D, D)
    g1 = poly_add({}, D2, -1)
    for i in range(5):
        g1 = poly_add(g1, poly_mul(Q_num[i][i], Q_num[i][i]), 1)

    # 4. sum Q_{i,4-i}^2 = 1 => sum Q_num[i][4-i]^2 - D^2 = 0
    g2 = poly_add({}, D2, -1)
    for i in range(5):
        g2 = poly_add(g2, poly_mul(Q_num[i][4-i], Q_num[i][4-i]), 1)

    for name, f in [("f1 (Tr(Q)=1)", f1), ("f2 (Tr(P_anti Q)=1)", f2), ("g1 (sum Q_ii^2=1)", g1), ("g2 (sum Q_{i,4-i}^2=1)", g2)]:
        degs = sorted(set(sum(m) for m in f)) if f else []
        print(f"{name}: terms={len(f)}, degs={degs[:5]}..{degs[-5:] if degs else []}")
    print(f"Elapsed: {time.time() - t0:.2f}s")

if __name__ == "__main__":
    main()
