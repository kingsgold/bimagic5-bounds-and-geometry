#!/usr/bin/env python3
"""Test irreducibility / component degrees of inv_5_minus (deg 32 in P^6, deg 16 in P^3)
and V_skew (deg 64 in P^7) via generic hyperplane sections + univariate lex/FGLM factorization over F_p!"""

from __future__ import annotations
import json
import random
import subprocess
from pathlib import Path

from explore_inv5 import BASELINE_PATH
from inv5_elim import build_inv5_basis_and_forms

def poly_modp_gcd(a: list[int], b: list[int], p: int) -> list[int]:
    while b:
        # poly divmod a % b
        a = list(a)
        while len(a) >= len(b) and b:
            if a[-1] != 0:
                fac = (a[-1] * pow(b[-1], p - 2, p)) % p
                shift = len(a) - len(b)
                for i, c in enumerate(b):
                    a[shift + i] = (a[shift + i] - fac * c) % p
            a.pop()
        while a and a[-1] == 0:
            a.pop()
        a, b = b, a
    if a:
        inv = pow(a[-1], p - 2, p)
        a = [(c * inv) % p for c in a]
    return a

def poly_modp_mul(a: list[int], b: list[int], mod_poly: list[int], p: int) -> list[int]:
    res = [0] * (len(a) + len(b) - 1 if a and b else 0)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            res[i + j] = (res[i + j] + ca * cb) % p
    while len(res) >= len(mod_poly):
        if res[-1] != 0:
            fac = (res[-1] * pow(mod_poly[-1], p - 2, p)) % p
            sh = len(res) - len(mod_poly)
            for i, c in enumerate(mod_poly):
                res[sh + i] = (res[sh + i] - fac * c) % p
        res.pop()
    while res and res[-1] == 0:
        res.pop()
    return res

def poly_modp_pow_x(e: int, mod_poly: list[int], p: int) -> list[int]:
    res = [1]
    base = [0, 1]
    while e > 0:
        if e & 1:
            res = poly_modp_mul(res, base, mod_poly, p)
        base = poly_modp_mul(base, base, mod_poly, p)
        e >>= 1
    return res

def distinct_degree_factor_degrees(f: list[int], p: int) -> list[tuple[int, int]]:
    """Return list of (factor_deg, multiplicity_of_deg) via Cantor-Zassenhaus DDF."""
    # First check squarefree: gcd(f, f')
    df = [(i * f[i]) % p for i in range(1, len(f))]
    while df and df[-1] == 0:
        df.pop()
    g = poly_modp_gcd(f, df, p)
    deg_non_sqfree = len(g) - 1
    # Run DDF on f / gcd? Even simpler: just return DDF on f_sf = f / g
    # Actually let's do poly exact div
    def poly_div(a, b):
        a = list(a)
        q = [0] * (len(a) - len(b) + 1)
        inv_lc = pow(b[-1], p - 2, p)
        while len(a) >= len(b):
            if a[-1] != 0:
                fac = (a[-1] * inv_lc) % p
                sh = len(a) - len(b)
                q[sh] = fac
                for i, c in enumerate(b):
                    a[sh + i] = (a[sh + i] - fac * c) % p
            a.pop()
        return q

    f_sf = poly_div(f, g) if deg_non_sqfree > 0 else list(f)
    h = [0, 1]  # x
    d = 1
    out = []
    cur = list(f_sf)
    while len(cur) - 1 >= 2 * d:
        # h = h^p mod cur
        # Since p is large, compute pow_mod(h, p, cur)
        res = [1]
        base = list(h)
        e = p
        while e:
            if e & 1:
                res = poly_modp_mul(res, base, cur, p)
            base = poly_modp_mul(base, base, cur, p)
            e >>= 1
        h = res
        # gcd(h - x, cur)
        hx = list(h)
        if len(hx) < 2:
            hx += [0] * (2 - len(hx))
        hx[1] = (hx[1] - 1) % p
        while hx and hx[-1] == 0:
            hx.pop()
        gd = poly_modp_gcd(cur, hx, p)
        deg_gd = len(gd) - 1
        if deg_gd > 0:
            assert deg_gd % d == 0
            out.append((d, deg_gd // d))
            cur = poly_div(cur, gd)
            # reduce h mod cur
            h = poly_modp_mul(h, [1], cur, p)
        d += 1
    if len(cur) - 1 > 0:
        out.append((len(cur) - 1, 1))
    return out, deg_non_sqfree

if __name__ == "__main__":
    print("Helper loaded.")
