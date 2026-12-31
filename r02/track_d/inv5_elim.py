#!/usr/bin/env python3
"""Exact symbolic elimination of inv_5_minus via the 3+4 bilinear split."""

from __future__ import annotations
from fractions import Fraction
import json
import math
from pathlib import Path

from explore_inv5 import rref_fraction, nullspace_fraction, clear_denoms, BASELINE_PATH

# Multivariate polynomial represented as dict[tuple[int, ...], Fraction]
Poly = dict[tuple[int, ...], Fraction]

def poly_zero() -> Poly:
    return {}

def poly_const(c: Fraction | int, nvars: int) -> Poly:
    c = Fraction(c)
    if c == 0:
        return {}
    return {(0,) * nvars: c}

def poly_var(idx: int, nvars: int) -> Poly:
    e = [0] * nvars
    e[idx] = 1
    return {tuple(e): Fraction(1)}

def poly_clean(p: Poly) -> Poly:
    return {k: v for k, v in p.items() if v != 0}

def poly_add(a: Poly, b: Poly, sign: int = 1) -> Poly:
    res = dict(a)
    for k, v in b.items():
        nv = res.get(k, Fraction(0)) + sign * v
        if nv == 0:
            res.pop(k, None)
        else:
            res[k] = nv
    return res

def poly_scale(a: Poly, c: Fraction | int) -> Poly:
    c = Fraction(c)
    if c == 0:
        return {}
    return {k: v * c for k, v in a.items()}

def poly_mul(a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return {}
    res: Poly = {}
    for ea, ca in a.items():
        for eb, cb in b.items():
            ec = tuple(x + y for x, y in zip(ea, eb))
            res[ec] = res.get(ec, Fraction(0)) + ca * cb
    return poly_clean(res)

def poly_str(p: Poly, names: list[str]) -> str:
    if not p:
        return "0"
    # Sort by total degree desc, then lex
    items = sorted(p.items(), key=lambda kv: (-sum(kv[0]), tuple(-x for x in kv[0])))
    parts = []
    for exp, coeff in items:
        mon_parts = []
        for i, e in enumerate(exp):
            if e == 1:
                mon_parts.append(names[i])
            elif e > 1:
                mon_parts.append(f"{names[i]}^{e}")
        mon = "*".join(mon_parts)
        if not mon:
            parts.append(str(coeff))
        elif coeff == 1:
            parts.append(mon)
        elif coeff == -1:
            parts.append(f"-{mon}")
        else:
            parts.append(f"{coeff}*{mon}")
    return " + ".join(parts).replace(" + -", " - ")

def poly_primitive_int(p: Poly) -> tuple[Poly, Fraction]:
    if not p:
        return {}, Fraction(0)
    lcm = math.lcm(*(c.denominator for c in p.values()))
    ints = [int(c * lcm) for c in p.values()]
    g = math.gcd(*(abs(x) for x in ints))
    scale = Fraction(lcm, g)
    return {k: Fraction(int(c * scale)) for k, c in p.items()}, scale

def poly_eval(p: Poly, vals: list[Fraction | int]) -> Fraction:
    tot = Fraction(0)
    for exp, c in p.items():
        term = c
        for v, e in zip(vals, exp):
            if e:
                term *= v ** e
        tot += term
    return tot

def build_inv5_basis_and_forms():
    base = json.loads(BASELINE_PATH.read_text())
    lines = [ln["indices"] for ln in base["lines"]]
    p5 = base["g32"]["perms"][5]
    p15 = base["g32"]["perms"][15]

    line_eqs = []
    for L in lines:
        row = [Fraction(0)] * 25
        for c in L:
            row[c] += 1
        line_eqs.append(row)

    inv5_eqs = list(line_eqs)
    for i in range(25):
        row = [Fraction(0)] * 25
        row[i] += 1
        row[p5[i]] += 1
        inv5_eqs.append(row)

    eq_plus = list(inv5_eqs)
    eq_minus = list(inv5_eqs)
    for i in range(25):
        rp = [Fraction(0)] * 25
        rp[i] += 1
        rp[p15[i]] -= 1
        eq_plus.append(rp)
        rm = [Fraction(0)] * 25
        rm[i] += 1
        rm[p15[i]] += 1
        eq_minus.append(rm)

    B_plus = [clear_denoms(v) for v in nullspace_fraction(eq_plus, 25)]
    B_minus = [clear_denoms(v) for v in nullspace_fraction(eq_minus, 25)]
    B = B_plus + B_minus

    named_combos = [
        ("E1", [(0, 1), (3, 1), (2, -2)]),
        ("E2", [(5, 1), (6, 1), (7, -2)]),
        ("E3", [(10, 1), (2, -1)]),
        ("O1", [(0, 1), (3, -1)]),
        ("O2", [(5, 1), (6, -1)]),
    ]
    mats = {}
    for name, combo in named_combos:
        M = [[0] * 7 for _ in range(7)]
        for a in range(7):
            for b in range(a, 7):
                val = 0
                for line_idx, coeff in combo:
                    val += coeff * sum(B[a][c] * B[b][c] for c in lines[line_idx])
                M[a][b] = M[b][a] = val
        g = math.gcd(*[abs(M[a][b]) for a in range(7) for b in range(7)])
        if g > 1:
            M = [[M[a][b] // g for b in range(7)] for a in range(7)]
        mats[name] = M
    return B, mats

def main() -> None:
    B, mats = build_inv5_basis_and_forms()
    w_names = ["u3", "u4", "u5", "u6"]
    w = [poly_var(i, 4) for i in range(4)]

    # Build L_{r, j}(w) for O1 (r=0) and O2 (r=1), j=0,1,2 corresponding to u0, u1, u2
    # In symmetric matrix M: quadratic form is sum_{a,b} M[a][b] u_a u_b = 2 * sum_{j=0..2, k=3..6} M[j][k] u_j u_k
    L = [[poly_zero() for _ in range(3)] for _ in range(2)]
    for r, oname in enumerate(["O1", "O2"]):
        M = mats[oname]
        for j in range(3):
            p = poly_zero()
            for k in range(4):
                c = M[j][3 + k]
                if c != 0:
                    p = poly_add(p, poly_scale(w[k], c))
            L[r][j] = p

    print("Linear matrix A(w) for (u0, u1, u2):")
    for r in range(2):
        for j in range(3):
            print(f"  L[{r}][{j}] = {poly_str(L[r][j], w_names)}")

    # 2x2 minors:
    # M0 = L[0][1]*L[1][2] - L[0][2]*L[1][1]
    # M1 = L[0][2]*L[1][0] - L[0][0]*L[1][2]
    # M2 = L[0][0]*L[1][1] - L[0][1]*L[1][0]
    M0 = poly_add(poly_mul(L[0][1], L[1][2]), poly_mul(L[0][2], L[1][1]), -1)
    M1 = poly_add(poly_mul(L[0][2], L[1][0]), poly_mul(L[0][0], L[1][2]), -1)
    M2 = poly_add(poly_mul(L[0][0], L[1][1]), poly_mul(L[0][1], L[1][0]), -1)

    # Check common integer scale factor of M0, M1, M2
    all_coeffs = list(M0.values()) + list(M1.values()) + list(M2.values())
    g_m = math.gcd(*(int(abs(c)) for c in all_coeffs))
    print(f"\nCommon gcd of minors M0, M1, M2: {g_m}")
    M_vec = [poly_scale(M0, Fraction(1, g_m)), poly_scale(M1, Fraction(1, g_m)), poly_scale(M2, Fraction(1, g_m))]
    for j in range(3):
        print(f"  M{j}(w) = {poly_str(M_vec[j], w_names)}")

    # Verify O1(M(w), w) == 0 and O2(M(w), w) == 0 identically
    for r in range(2):
        chk = poly_zero()
        for j in range(3):
            chk = poly_add(chk, poly_mul(L[r][j], M_vec[j]))
        assert chk == {}, f"Identity check failed for O{r+1}"
    print("Verified: O1(M(w), w) == 0 and O2(M(w), w) == 0 identically!")

    # Notice what M2 is! Let's check if M0, M1, M2 have a common linear factor in Q[w]!
    # Compute A_k(w) = E_k^+(M(w)) (deg 4) and B_k(w) = E_k^-(w) (deg 2)
    A_polys = []
    B_polys = []
    for ename in ["E1", "E2", "E3"]:
        Mat = mats[ename]
        A_k = poly_zero()
        for i in range(3):
            for j in range(3):
                if Mat[i][j] != 0:
                    A_k = poly_add(A_k, poly_scale(poly_mul(M_vec[i], M_vec[j]), Mat[i][j]))
        B_k = poly_zero()
        for i in range(4):
            for j in range(4):
                if Mat[3 + i][3 + j] != 0:
                    B_k = poly_add(B_k, poly_scale(poly_mul(w[i], w[j]), Mat[3 + i][3 + j]))
        A_polys.append(A_k)
        B_polys.append(B_k)
        print(f"\n{ename}:")
        print(f"  A_{ename}(w) [deg 4, {len(A_k)} terms] = {poly_str(A_k, w_names)}")
        print(f"  B_{ename}(w) [deg 2, {len(B_k)} terms] = {poly_str(B_k, w_names)}")

    # Also print E1 - E2!
    A12_diff = poly_add(A_polys[0], A_polys[1], -1)
    B12_diff = poly_add(B_polys[0], B_polys[1], -1)
    print(f"\nE1 - E2:")
    print(f"  A1 - A2 = {poly_str(A12_diff, w_names)}")
    print(f"  B1 - B2 = {poly_str(B12_diff, w_names)}")

    # Compute the 3 sextics S_{ij} = A_i * B_j - A_j * B_i
    for (i, j, label) in [(0, 1, "S12"), (0, 2, "S13"), (1, 2, "S23")]:
        S = poly_add(poly_mul(A_polys[i], B_polys[j]), poly_mul(A_polys[j], B_polys[i]), -1)
        S_prim, _ = poly_primitive_int(S)
        print(f"\n{label} [deg 6, {len(S_prim)} terms]")

if __name__ == "__main__":
    main()
